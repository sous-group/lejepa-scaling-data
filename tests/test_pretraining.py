import csv
from fractions import Fraction
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

import numpy as np

from scripts import build_bvd_parent_split as parent_split
from scripts import build_bvd_video_lance as bvd
from scripts import build_pretraining_store as store
from scripts import mixture_contract, prepare_pretraining
from scripts.pretraining_metadata import source_batches, write_json


ROOT = Path(__file__).resolve().parents[1]


def video(frames):
    import av

    output = io.BytesIO()
    with av.open(output, mode='w', format='mp4') as container:
        stream = container.add_stream('libx264', rate=8)
        stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
        stream.codec_context.thread_count = 1
        for index in range(frames):
            rgb = np.empty((48, 64, 3), dtype=np.uint8)
            rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2] = index % 251, (index * 7) % 251, (index * 13) % 251
            frame = av.VideoFrame.from_ndarray(rgb, format='rgb24')
            frame.pts, frame.time_base = index, Fraction(1, 8)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


class PretrainingPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='lejepa-pretraining-')
        cls.root = Path(cls.temporary.name)
        cls.payloads = {length: video(length) for length in (8, 24, 80, 136)}
        cls.catalogs = {}
        # One parent has two scenes. A different parent is excluded by K710.
        cls.parents = ['p0000000000', 'p0000000000', 'p0000000001', 'p0000000002',
                       'p0000000003', 'p0000000004', 'k0000000000', 'p0000000005']
        bvd_root = cls.root / 'bvd-v-55m'
        (bvd_root / 'data').mkdir(parents=True)
        with tarfile.open(bvd_root / 'data/0000.tar', 'w') as archive:
            for i, parent in enumerate(cls.parents):
                length = 8 if i == 7 else 136 if i in (0, 3) else 24
                metadata = json.dumps(dict(id=parent, webpage_url='https://www.youtube.com/watch?v=' + parent,
                                          scene_index=i, start_time=0, end_time=length / 8, duration=length / 8)).encode()
                for suffix, payload in (('mp4', cls.payloads[length]), ('json', metadata)):
                    member = tarfile.TarInfo(f'{i:04d}.{suffix}')
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
        result = subprocess.run([sys.executable, '-m', 'scripts.build_bvd_video_lance',
                                 '--root', str(bvd_root), '--workers', '1'], cwd=ROOT,
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        cls.catalogs['bvd'] = bvd_root / 'full' / bvd.OUTPUT_NAME / 'catalog.json'
        cls.metadata = cls.root / 'k710/metadata'
        for name in parent_split.K710_FILES:
            path = cls.metadata / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('k0000000000_000001_000010.mp4\n' if name.endswith('.txt') else 'youtube_id\nk0000000000\n')
        cls.holdout = cls.root / 'parents.txt'
        cls.holdout.write_text('p0000000000\np0000000001\n')
        for dataset in ('pe', 'ssv2', 'k710'):
            inputs = cls.root / (dataset + '-inputs')
            inputs.mkdir()
            inventory = inputs / 'sources.jsonl'
            rows = []
            for i in range(8):
                length = 80 if dataset == 'k710' else (8 if i == 7 else 136 if i == 3 else 24)
                path = inputs / f'{i:04d}.mp4'
                path.write_bytes(cls.payloads[length])
                rows.append(dict(path=path.name, video_id=str(i), label=i))
            inventory.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            output = cls.root / (dataset + '-indexed')
            plan = store.prepare(dataset, inventory, output, sources_per_part=4, holdout_count=2)
            # Finalization must fail before all independently produced parts exist.
            with cls._assert_raises(FileNotFoundError):
                store.finalize(output, plan)
            for i in reversed(range(plan['parts'])):
                store.convert_part(output, plan, i, workers=2 if dataset == 'pe' else 1)
            store.finalize(output, plan)
            cls.catalogs[dataset] = output / 'catalog.json'
        cls.output = cls.root / 'frozen'
        cls.manifest = prepare_pretraining.build(cls.root, cls.output, catalogs=cls.catalogs,
            k710_metadata=cls.metadata, heldout_parents=cls.holdout, validation_count=2, holdout_sources=3)

    @staticmethod
    def _assert_raises(exception):
        return unittest.TestCase().assertRaises(exception)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_indexes_and_pins_are_readable(self):
        manifest, _ = mixture_contract.load_manifest(self.output / 'manifest.json', verify=True)
        self.assertEqual([s['name'] for s in manifest['sources']], ['bvd', 'pe', 'k710', 'ssv2'])
        for source in manifest['sources']:
            records = np.load(source['sources'], allow_pickle=False)
            slots = np.load(source['slots'], allow_pickle=False)
            validation = np.load(source['validation'], allow_pickle=False)
            self.assertEqual(records.dtype, mixture_contract.SOURCE_DTYPE)
            self.assertEqual(validation.dtype, mixture_contract.WINDOW_DTYPE)
            self.assertEqual(len(slots), len(records) + 1)
            self.assertFalse(np.intersect1d(records['source'], validation['source']).size)
        bvd_sources = np.load(self.output / 'bvd/sources.npy')
        self.assertEqual(bvd_sources['source'].tolist(), [3, 4, 5])
        self.assertEqual(bvd_sources['frames'].tolist(), [136, 24, 24])
        self.assertEqual(np.load(self.output / 'bvd/slots.npy').tolist(), [0, 3, 4, 5])

    def test_reference_windows_and_new_parent_split(self):
        output = self.root / 'preserved'
        parent_split.build(self.catalogs['bvd'], output, self.metadata,
                           heldout_parents=self.holdout, validation_array=self.output / 'bvd/validation.npy', holdout_count=2)
        original = self.output / 'profiles/bvd/validation_windows.jsonl'
        self.assertEqual(original.read_bytes(), (output / 'validation_windows.jsonl').read_bytes())
        first, second = self.root / 'new-parents-a', self.root / 'new-parents-b'
        for directory in (first, second):
            parent_split.build(self.catalogs['bvd'], directory, self.metadata, holdout_count=2)
        self.assertEqual((first / 'heldout_parent_ids.txt').read_bytes(), (second / 'heldout_parent_ids.txt').read_bytes())

    def test_tampered_pin_fails_and_existing_output_is_preserved(self):
        path = self.output / 'ssv2/slots.npy'
        original = path.read_bytes()
        try:
            path.write_bytes(original + b'changed')
            with self.assertRaises(RuntimeError):
                mixture_contract.load_manifest(self.output / 'manifest.json', verify=True)
        finally:
            path.write_bytes(original)
        with self.assertRaises(FileExistsError):
            prepare_pretraining.build(self.root, self.output, catalogs=self.catalogs)

    def test_corrupt_physical_layout_is_rejected_across_batch_boundaries(self):
        original = json.loads(self.catalogs['pe'].read_text())
        retained = self.catalogs['pe'].parent / original['retained_tsv']
        with retained.open() as stream:
            reader = csv.DictReader(stream, delimiter='\t')
            fields, rows = reader.fieldnames, list(reader)
        rows[4]['source_chunk_start_frame'] = '65'
        altered = retained.with_name('bad-retained.tsv')
        with altered.open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
            writer.writeheader()
            writer.writerows(rows)
        catalog = dict(original, retained_tsv=altered.name, retained_tsv_sha256=mixture_contract.sha256(altered))
        path = retained.with_name('bad-catalog.json')
        write_json(path, catalog)
        with self.assertRaisesRegex(ValueError, 'missing/overlapping'):
            list(source_batches(path, block_size=1024))
        valid = list(source_batches(self.catalogs['pe'], block_size=1024))
        self.assertEqual(sum(len(batch[0]) for batch in valid), 8)

    def test_part_resume_and_raw_source_identity(self):
        output = self.catalogs['pe'].parent
        plan = store.load_plan(output)
        before = (output / 'parts/00000/receipt.json').read_bytes()
        store.convert_part(output, plan, 0, workers=1)
        self.assertEqual(before, (output / 'parts/00000/receipt.json').read_bytes())
        catalog = (output / 'catalog.json').read_bytes()
        store.finalize(output, plan)
        self.assertEqual(catalog, (output / 'catalog.json').read_bytes())
        item = json.loads(Path(plan['source_manifest']).read_text().splitlines()[0])
        item['sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'source bytes differ'):
            store.convert_source(('pe', item))

    def test_archive_input_and_cli(self):
        archive = self.root / 'input.tar'
        with tarfile.open(archive, 'w') as stream:
            info = tarfile.TarInfo('nested/clip.mp4')
            info.size = len(self.payloads[24])
            stream.addfile(info, io.BytesIO(self.payloads[24]))
        inventory = self.root / 'archive-input.jsonl'
        inventory.write_text(json.dumps(dict(archive=archive.name, member='nested/clip.mp4')) + '\n')
        output = self.root / 'cli-indexed'
        command = [sys.executable, '-m', 'scripts.build_pretraining_store', '--dataset', 'ssv2',
                   '--sources', str(inventory), '--output', str(output), '--workers', '1']
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        catalog = json.loads((output / 'catalog.json').read_text())
        self.assertEqual(catalog['source_videos'], 1)
        self.assertEqual(catalog['records'], 1)

    def test_reference_catalog_identity_is_required(self):
        fake = self.root / 'wrong-reference'
        (fake / 'bvd').mkdir(parents=True)
        validation = fake / 'bvd/validation.npy'
        validation.write_bytes((self.output / 'bvd/validation.npy').read_bytes())
        manifest = json.loads((self.output / 'manifest.json').read_text())
        manifest['sources'][0]['catalog_sha256'] = '0' * 64
        write_json(fake / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'different catalog'):
            parent_split.build(self.catalogs['bvd'], self.root / 'rejected-reference', self.metadata,
                               heldout_parents=self.holdout, validation_array=validation, holdout_count=2)

    @unittest.skipUnless(os.environ.get('LEJEPA_PRETRAINING_REPO'), 'set LEJEPA_PRETRAINING_REPO for loader integration')
    def test_published_cpu_reader(self):
        program = '''
import io, sys
import av
import numpy as np
sys.path.insert(0, sys.argv[1])
import sampling
from data import SlotSource, assemble_packets, check_disjoint
manifest, _ = sampling.load_manifest(sys.argv[2], verify=True)
train, val = [], []
for index, info in enumerate(manifest['sources']):
    train.append(SlotSource(info, source_index=index, seed=0, training=True))
    val.append(SlotSource(info, source_index=index, seed=0, training=False))
    for src in (train[-1], val[-1]):
        for slot in range(src.size):
            shard, source, segments = src.requests(slot, slot)
            requests = [(0, i, row, start, count, source) for i, (row, start, count) in enumerate(segments)]
            parts = src.read_group(shard, requests)
            clip = assemble_packets([p[2] for p in sorted(parts, key=lambda p: p[1])])
            with av.open(io.BytesIO(b''.join(clip.packets)), format='h264') as decoder:
                frames = list(decoder.decode(video=0))
            assert len(clip.target_pts) == 16 and len(frames) == len(clip.packet_pts)
            assert np.isin(clip.target_pts, clip.packet_pts).all()
# Force a 16-frame request spanning the 64-frame boundary of a BVD source.
record = train[0].records[0]
shard, source, segments = sampling.window_requests(record, 60)
assert len(segments) == 2
parts = train[0].read_group(shard, [(0,i,row,start,count,source) for i,(row,start,count) in enumerate(segments)])
clip = assemble_packets([p[2] for p in sorted(parts, key=lambda p: p[1])])
assert len(clip.target_pts) == 16
with av.open(io.BytesIO(b''.join(clip.packets)), format='h264') as decoder:
    assert len(list(decoder.decode(video=0))) == len(clip.packet_pts)
check_disjoint(train, val)
print('All four stores, validation windows, and cross-blob range reads passed.')
'''
        python = os.environ.get('LEJEPA_PRETRAINING_PYTHON', sys.executable)
        result = subprocess.run([python, '-c', program, os.environ['LEJEPA_PRETRAINING_REPO'],
                                 str(self.output / 'manifest.json')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()
