"""Convert an ordered JSONL inventory of raw clips into indexed pretraining stores.

PE/SSv2 reuse the existing BVD media core, as in the production data pipeline.
K710 uses its archived 360-pixel-cap encoder and PTS resampler. This raw-video
route does not recreate the JPEG round trip used by the historical K710 store.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import tarfile
import tempfile

import numpy as np

from scripts import build_bvd_video_lance as bvd
from scripts import k710_video
from scripts.mixture_contract import sha256
from scripts.pretraining_metadata import require, write_json


FIELDS = ('source_selection_index', 'source_chunk_index', 'source_chunk_start_frame',
          'source_logical_frames_8fps', 'source_video_chunk_count', 'encoded_frames',
          'source_chunk_natural_frames', 'padding_frames', 'row_index', 'shard',
          'parent_video_id', 'label', 'source_video_sha256', 'video_sha256')


def code_hashes():
    root = Path(__file__).parent
    return {name: sha256(root / name) for name in
            ('build_pretraining_store.py', 'build_bvd_video_lance.py',
             'build_ssv2_full_video_lance_shard.py', 'indexed_h264.py', 'k710_video.py',
             'bvd_epoch_sampling.py', 'pretraining_metadata.py', 'mixture_contract.py')}


def source_payload(item):
    if 'archive' in item:
        with tarfile.open(item['archive']) as bundle:
            member = bundle.getmember(item['member'])
            require(member.isfile() and member.size > 0, 'empty or non-file archive member')
            with bundle.extractfile(member) as stream:
                return stream.read()
    return Path(item['path']).read_bytes()


def prepare(dataset, sources_path, output, sources_per_part, holdout_count):
    require(sources_per_part > 0 and holdout_count > 0, 'part size and holdout count must be positive')
    sources_path, output = Path(sources_path).resolve(), Path(output).resolve()
    require(not output.exists(), 'output exists; use --index/--finalize-only to resume a prepared store')
    sources, identities, video_ids = [], set(), set()
    with sources_path.open() as stream:
        for line in stream:
            item = json.loads(line)
            require(('path' in item) != ('archive' in item), 'each source needs path OR archive/member')
            key = 'archive' if 'archive' in item else 'path'
            item[key] = str((sources_path.parent / item[key]).resolve())
            require(Path(item[key]).is_file(), f'missing source: {item[key]}')
            if key == 'archive':
                require(isinstance(item.get('member'), str) and item['member'], 'missing archive member')
            identity = (item[key], item.get('member', ''))
            require(identity not in identities, 'duplicate source path/member')
            identities.add(identity)
            item['video_id'] = str(item.get('video_id', Path(item.get('member', item[key])).stem))
            require(item['video_id'] not in video_ids, 'duplicate video_id; provide unique source identities')
            video_ids.add(item['video_id'])
            item['split'] = item.get('split', 'train')
            require(item['split'] in (('train', 'extended') if dataset == 'pe' else ('train',)),
                    'only training sources belong in a pretraining inventory')
            item['label'] = int(item.get('label', -1))
            require(-1 <= item['label'] < 1 << 15, 'label exceeds Lance int16 range')
            item['source_id'] = len(sources)
            if 'sha256' not in item:
                item['sha256'] = hashlib.sha256(source_payload(item)).hexdigest()
            require(len(item['sha256']) == 64 and all(c in '0123456789abcdef' for c in item['sha256']),
                    'invalid source SHA256')
            sources.append(item)
    require(sources, 'empty source inventory')
    output.mkdir(parents=True)
    frozen = output / 'sources.jsonl'
    with frozen.open('w') as stream:
        for item in sources:
            stream.write(json.dumps(item, sort_keys=True) + '\n')
    plan = dict(format='indexed_pretraining_plan_v1', dataset=dataset, source_videos=len(sources),
                sources_per_part=sources_per_part, parts=math.ceil(len(sources) / sources_per_part),
                source_manifest=str(frozen), source_manifest_sha256=sha256(frozen),
                holdout_count=holdout_count, code_sha256=code_hashes(),
                input_kind='raw_video', historical_pixel_parity=False)
    write_json(output / 'plan.json', plan)
    return plan


def load_plan(output):
    output = Path(output).resolve()
    plan = json.loads((output / 'plan.json').read_text())
    require(plan['code_sha256'] == code_hashes(), 'conversion code changed since preparation')
    require(sha256(plan['source_manifest']) == plan['source_manifest_sha256'], 'frozen source inventory changed')
    return plan


def convert_source(task):
    dataset, item = task
    payload = source_payload(item)
    require(hashlib.sha256(payload).hexdigest() == item['sha256'], 'source bytes differ from the frozen inventory')
    video_id, source = item['video_id'], item['source_id']
    if dataset != 'k710':
        rows = bvd.process_source(Path(item.get('path', item.get('member'))), video_id=video_id,
            source_selection_index=source, source_shard=item.get('archive', item.get('path')),
            source_member=item.get('member', Path(item.get('path', '')).name),
            metadata=dict(parent_video_id=item.get('parent_video_id', video_id)),
            source_payload=payload, source_video_sha256=item['sha256'], source_video_bytes=len(payload))
        for row in rows:
            row.update(dataset=dataset, source_split=item['split'], label=item['label'])
        return rows
    # The archived K710 reader accepts a filename; extracted archive members
    # live only in a worker-owned temporary file, never beside source data.
    with tempfile.NamedTemporaryFile(suffix='.video') as stream:
        stream.write(payload)
        stream.flush()
        blocks = k710_video.convert_frames(k710_video.raw_frames(stream.name), source,
                                           source_hash=item['sha256'], source_kind='raw_video')
    require(len(blocks) == 1 and 16 <= blocks[0]['encoded_frames'] <= 96,
            'K710 requires one 16-96-frame clip at 8 fps; provide trimmed source clips')
    block = blocks[0]
    frames = block['encoded_frames']
    row = dict(block, selection_index=bvd.selection_index(source, 0), source_selection_index=source,
               source_chunk_index=0, source_chunk_start_frame=0, source_logical_frames_8fps=frames,
               source_video_chunk_count=1, source_chunk_natural_frames=frames, padding_frames=0,
               temporal_phase=0, source_scene_id=video_id, parent_video_id=item.get('parent_video_id', video_id),
               video_id=video_id + '-c000000', label=item['label'], row_index=-1, shard='',
               video_bytes=len(block['h264']), video_sha256=block['payload_sha256'],
               source_video_sha256=item['sha256'], payload=block['h264'],
               _encode_audit=dict(frames=frames, width=block['width'], height=block['height']))
    return [row]


def verify_part(output, plan, index):
    import lance

    part = output / 'parts' / f'{index:05d}'
    receipt = json.loads((part / 'receipt.json').read_text())
    require(receipt['plan_sha256'] == sha256(output / 'plan.json') and receipt['index'] == index,
            'part belongs to a different plan')
    require(receipt['retained_sha256'] == sha256(part / 'retained.tsv'), 'part metadata changed')
    for relative, digest in receipt['lance_manifests'].items():
        require(sha256(part / relative) == digest, 'Lance version manifest changed')
    ds = lance.dataset(str(part / 'shard.lance'), version=receipt['version'])
    require(ds.count_rows() == receipt['rows'], 'Lance row count changed')
    return receipt


def convert_part(output, plan, index, workers):
    output = Path(output).resolve()
    require(0 <= index < plan['parts'] and workers > 0, 'invalid part index or worker count')
    final = output / 'parts' / f'{index:05d}'
    if final.exists():
        return verify_part(output, plan, index)
    final.parent.mkdir(exist_ok=True)
    lock = final.with_suffix('.lock')
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    try:
        start = index * plan['sources_per_part']
        stop = min(start + plan['sources_per_part'], plan['source_videos'])
        with Path(plan['source_manifest']).open() as stream:
            tasks = [(plan['dataset'], json.loads(line)) for i, line in enumerate(stream) if start <= i < stop]
        with tempfile.TemporaryDirectory(prefix=f'.{index:05d}-', dir=final.parent) as temporary:
            stage = Path(temporary)
            if workers == 1:
                groups = list(map(convert_source, tasks))
            else:
                with ProcessPoolExecutor(workers, mp_context=mp.get_context('spawn')) as pool:
                    groups = list(pool.map(convert_source, tasks, chunksize=1))
            rows = [row for group in groups for row in group]
            for i, row in enumerate(rows):
                row['row_index'], row['shard'] = i, f'parts/{index:05d}/shard.lance'
            audit = bvd.write_and_audit_shard(stage / 'shard.lance', rows)
            with (stage / 'retained.tsv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter='\t', lineterminator='\n')
                writer.writeheader()
                writer.writerows({key: row[key] for key in FIELDS} for row in rows)
            import lance
            ds = lance.dataset(str(stage / 'shard.lance'))
            receipt = dict(index=index, plan_sha256=sha256(output / 'plan.json'), source_start=start,
                           sources=stop - start, rows=len(rows), version=int(ds.version), audit=audit,
                           retained_sha256=sha256(stage / 'retained.tsv'),
                           lance_manifests={str(p.relative_to(stage)): sha256(p)
                                            for p in (stage / 'shard.lance/_versions').rglob('*.manifest')})
            require(receipt['lance_manifests'], 'Lance version metadata is missing')
            write_json(stage / 'receipt.json', receipt)
            os.rename(stage, final)
        return receipt
    finally:
        lock.unlink()


def finalize(output, plan):
    output = Path(output).resolve()
    receipts = [verify_part(output, plan, i) for i in range(plan['parts'])]
    require(sum(r['sources'] for r in receipts) == plan['source_videos'], 'incomplete source coverage')
    if (output / 'catalog.json').exists():
        catalog = json.loads((output / 'catalog.json').read_text())
        require(catalog['plan_sha256'] == sha256(output / 'plan.json')
                and catalog['retained_tsv_sha256'] == sha256(output / catalog['retained_tsv']),
                'finalized catalog inputs changed')
        if 'index' in catalog:
            require(catalog['index_sha256'] == sha256(catalog['index']), 'finalized routing index changed')
        require((output / 'audit/global_audit.json').is_file(),
                'catalog publication was interrupted before its audit; inspect the existing output')
        return catalog
    temporary = output / 'retained.tsv.tmp'
    with temporary.open('wb') as target:
        for i in range(plan['parts']):
            with (output / 'parts' / f'{i:05d}' / 'retained.tsv').open('rb') as stream:
                header = stream.readline()
                if i == 0:
                    target.write(header)
                shutil.copyfileobj(stream, target)
    os.replace(temporary, output / 'retained.tsv')
    shards, offset = [], 0
    for i, receipt in enumerate(receipts):
        shards.append(dict(path=f'parts/{i:05d}/shard.lance', rows=receipt['rows'],
                           global_start=offset, version=receipt['version']))
        offset += receipt['rows']
    catalog = dict(format='LeJEPA indexed pretraining store v1', dataset=plan['dataset'],
                   records=offset, source_videos=plan['source_videos'], shards=shards,
                   parameters=bvd.production_parameters(), retained_tsv='retained.tsv',
                   retained_tsv_sha256=sha256(output / 'retained.tsv'),
                   plan=str(output / 'plan.json'), plan_sha256=sha256(output / 'plan.json'),
                   source_manifest=plan['source_manifest'], source_manifest_sha256=plan['source_manifest_sha256'])
    if plan['dataset'] == 'k710':
        with (output / 'retained.tsv').open() as stream:
            rows = list(csv.DictReader(stream, delimiter='\t'))
        n = len(rows)
        require(n == plan['source_videos'] and 0 < plan['holdout_count'] < n, 'invalid K710 source/holdout count')
        ids = np.asarray([int(r['source_selection_index']) for r in rows], dtype=np.int64)
        require(np.array_equal(ids, np.arange(n)), 'K710 source order changed')
        lengths = np.asarray([int(r['encoded_frames']) for r in rows], dtype=np.int32)
        heldout = np.sort(np.random.default_rng(0).choice(ids, plan['holdout_count'], replace=False))
        shard_ids = {s['path']: i for i, s in enumerate(shards)}
        require(len(shards) <= 32768, 'K710 profile shard IDs exceed int16')
        with (output / 'index.npz.tmp').open('wb') as stream:
            np.savez(stream, source_ids=ids, source_lengths=lengths, heldout_ids=heldout,
                     source_block_offsets=np.arange(n + 1), block_source_indices=ids,
                     block_shards=np.asarray([shard_ids[r['shard']] for r in rows], dtype=np.int16),
                     block_rows=np.asarray([int(r['row_index']) for r in rows], dtype=np.int32),
                     block_starts=np.zeros(n, dtype=np.int32), block_lengths=lengths)
        os.replace(output / 'index.npz.tmp', output / 'index.npz')
        catalog.update(format='flexible_indexed_h264_v1', parameters=k710_video.PARAMETERS,
                       index=str(output / 'index.npz'), index_sha256=sha256(output / 'index.npz'))
    write_json(output / 'catalog.json', catalog)
    (output / 'audit').mkdir(exist_ok=True)
    write_json(output / 'audit/global_audit.json', dict(status='complete', catalog_sha256=sha256(output / 'catalog.json'),
               records=offset, source_videos=plan['source_videos'], completed_parts=len(shards)))
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('pe', 'k710', 'ssv2'), required=True)
    parser.add_argument('--sources', type=Path, help='ordered JSONL inventory; required for preparation')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sources-per-part', type=int, default=256)
    parser.add_argument('--holdout-count', type=int, default=2048, help='K710 validation source count')
    parser.add_argument('--workers', type=int, default=2)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare-only', action='store_true')
    action.add_argument('--index', type=int)
    action.add_argument('--finalize-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.index is not None or args.finalize_only:
        plan = load_plan(output)
        require(plan['dataset'] == args.dataset, 'dataset differs from the frozen plan')
    else:
        if not args.sources:
            parser.error('--sources is required for preparation')
        plan = prepare(args.dataset, args.sources, output, args.sources_per_part, args.holdout_count)
    if args.prepare_only:
        print(json.dumps(dict(parts=plan['parts'], source_videos=plan['source_videos'])))
        return
    if args.index is not None:
        convert_part(output, plan, args.index, args.workers)
    else:
        if not args.finalize_only:
            for i in range(plan['parts']):
                convert_part(output, plan, i, args.workers)
        finalize(output, plan)


if __name__ == '__main__':
    main()
