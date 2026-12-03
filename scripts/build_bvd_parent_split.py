"""Build BVD source metadata and a parent-disjoint split from a finalized catalog.

This replaces the unavailable historical parent-split entry point. Supplying
the published parent list and validation array preserves those selections;
otherwise a deterministic new split is produced and recorded as such.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from scripts.mixture_contract import WINDOW_DTYPE, mix64, sha256
from scripts.pretraining_metadata import catalog_layout, require, source_batches, write_json


METADATA_DTYPE = np.dtype([('source_frames', '<u4'), ('best_shard', '<u2'),
                          ('best_row', '<u4'), ('best_chunk', '<u2'),
                          ('parent_video_id', 'S11')])
K710_FILES = ('selection/k400.tsv', 'selection/k600.tsv', 'selection/k700.tsv',
             'k400_val.csv', 'k600_val.txt', 'k700_2020_val.csv')


def excluded_parents(root):
    """Exclude all K710 training and validation parent IDs, as in the old builder."""
    root = Path(root).resolve()
    ids, pins = set(), {}
    for name in K710_FILES:
        path = root / name
        pins[name] = sha256(path)
        with path.open() as stream:
            if name == 'k600_val.txt':
                selected = [Path(line.strip()).name[:11] for line in stream if line.strip().endswith('.mp4')]
            else:
                selected = [row['youtube_id'] for row in csv.DictReader(
                    stream, delimiter='\t' if name.endswith('.tsv') else ',')]
        require(all(re.fullmatch(r'[A-Za-z0-9_-]{11}', x) for x in selected), f'invalid YouTube ID in {name}')
        ids.update(selected)
    require(ids, 'K710 exclusion metadata is empty')
    return np.asarray(sorted(ids), dtype='S11'), pins


def build(catalog_path, output, k710_metadata, *, heldout_parents=None,
          validation_array=None, holdout_count=2048, seed=0):
    catalog_path, output = Path(catalog_path).resolve(), Path(output).resolve()
    catalog, _ = catalog_layout(catalog_path)
    require(holdout_count > 0, 'holdout count must be positive')
    audit_path = catalog_path.parent / 'audit/global_audit.json'
    audit = json.loads(audit_path.read_text())
    require(audit.get('status') in ('complete', 'pass'), 'BVD catalog has no completed audit')
    if 'catalog_sha256' in audit:
        require(audit['catalog_sha256'] == sha256(catalog_path), 'BVD audit refers to a different catalog')
    exclusions, metadata_pins = excluded_parents(k710_metadata)
    require(not validation_array or heldout_parents, 'reference validation requires an explicit parent list')
    output.mkdir(parents=True, exist_ok=False)
    size = catalog['source_videos']
    metadata = np.lib.format.open_memmap(output / 'source_metadata.npy', mode='w+',
                                         dtype=METADATA_DTYPE, shape=(size,))
    codes = np.lib.format.open_memmap(output / 'source_split_codes.npy', mode='w+', dtype='u1', shape=(size,))
    for records, parents, _ in source_batches(catalog_path, parents=True):
        if not len(records):
            continue
        start, end = int(records['source'][0]), int(records['source'][-1]) + 1
        block = metadata[start:end]
        block['source_frames'], block['best_shard'] = records['frames'], records['shard']
        block['best_row'], block['best_chunk'], block['parent_video_id'] = records['row'], 0, parents
        codes[start:end] = (records['frames'] >= 16).astype(np.uint8)
        codes[start:end][np.isin(parents, exclusions)] = 3
    metadata.flush()

    eligible = np.unique(metadata['parent_video_id'][codes == 1])
    if heldout_parents:
        lines = Path(heldout_parents).read_text().splitlines()
        require(all(re.fullmatch(r'[A-Za-z0-9_-]{11}', x) for x in lines), 'invalid held-out parent ID')
        holdout = np.asarray(sorted(lines), dtype='S11')
        require(len(holdout) == holdout_count and len(np.unique(holdout)) == holdout_count,
                'held-out parent count or uniqueness differs')
        require(np.isin(holdout, eligible).all(), 'held-out parents are missing, excluded, or have no usable scenes')
        selection = 'provided parent IDs'
    else:
        require(len(eligible) > holdout_count, 'not enough eligible parents for a disjoint split')
        # Parent names, rather than source/scene IDs, define a stable selection.
        scores = np.asarray([hashlib.sha256(str(seed).encode() + b':' + x).digest().hex()
                             for x in eligible], dtype='S64')
        holdout = np.sort(eligible[np.argsort(scores, kind='stable')[:holdout_count]])
        selection = 'new split: SHA256(seed:parent_id), lexicographic digest order'
    require(not np.isin(holdout, exclusions).any(), 'held-out parent overlaps K710')
    (output / 'heldout_parent_ids.txt').write_text(''.join(x.decode() + '\n' for x in holdout))
    for start in range(0, size, 1_000_000):
        end = min(start + 1_000_000, size)
        codes[start:end][np.isin(metadata['parent_video_id'][start:end], holdout)] = 2

    if validation_array:
        validation_array = Path(validation_array).resolve()
        reference_path = validation_array.parents[1] / 'manifest.json'
        reference = json.loads(reference_path.read_text())
        source = next(s for s in reference['sources'] if s['name'] == 'bvd')
        require((reference_path.parent / source['validation']).resolve() == validation_array
                and source['catalog_sha256'] == sha256(catalog_path),
                'reference validation manifest belongs to a different catalog')
        validation_key = source['validation']
        require(reference['sha256'].get(validation_key) == sha256(validation_array),
                'reference validation hash differs from its manifest')
        validation = np.load(validation_array, allow_pickle=False)
        require(validation.dtype == WINDOW_DTYPE and len(validation) == holdout_count,
                'reference validation dtype or count differs')
        require(np.all(validation['source'] < size), 'reference validation source is outside the catalog')
        selected = metadata[validation['source']]
        first_frames = np.where(selected['source_frames'] > 96, 64, selected['source_frames'])
        require(np.all(codes[validation['source']] == 2)
                and np.array_equal(np.sort(selected['parent_video_id']), holdout)
                and np.array_equal(validation['shard'], selected['best_shard'])
                and np.array_equal(validation['row'], selected['best_row'])
                and np.array_equal(validation['frames'], first_frames)
                and np.all(validation['blobs'] == 1)
                and np.all(validation['start'].astype(np.uint64) + 16 <= first_frames),
                'reference validation does not match this catalog; regenerate windows for new media')
        window_policy = 'provided validation array, checked against physical source layout'
    else:
        wanted = set(holdout.tolist())
        chosen = []
        for start in range(0, size, 1_000_000):
            block = metadata[start:start + 1_000_000]
            positions = np.flatnonzero((codes[start:start + len(block)] == 2) & (block['source_frames'] >= 16))
            for i in positions:
                parent = bytes(block['parent_video_id'][i])
                if parent in wanted:
                    chosen.append(start + int(i))
                    wanted.remove(parent)
            if not wanted:
                break
        require(not wanted, 'held-out parents have no valid windows')
        validation = np.zeros(holdout_count, dtype=WINDOW_DTYPE)
        for i, source in enumerate(sorted(chosen)):
            row = metadata[source]
            frames = 64 if row['source_frames'] > 96 else int(row['source_frames'])
            start = mix64(source + 0x54454D504F52414C) % (frames - 16 + 1)
            validation[i] = (source, row['best_shard'], row['best_row'], frames, 1, start)
        window_policy = 'new windows: first usable scene/first blob per parent; SplitMix64 temporal start'
    with (output / 'validation_windows.jsonl').open('w') as stream:
        for row in validation:
            stream.write(json.dumps(dict(source_selection_index=int(row['source']),
                shard=catalog['shards'][int(row['shard'])]['path'], shard_id=int(row['shard']),
                row_index=int(row['row']), encoded_frames=int(row['frames']), start_frame=int(row['start']))) + '\n')
    counts = np.bincount(codes, minlength=4)
    require(counts[1] > 0, 'BVD split has no training sources')
    codes.flush()
    del metadata, codes
    artifacts = ('source_metadata.npy', 'source_split_codes.npy', 'heldout_parent_ids.txt', 'validation_windows.jsonl')
    report = dict(format='BVD parent-level source split v1', heldout_parent_videos=holdout_count,
                  seed=seed, parent_selection=selection, validation_selection=window_policy,
                  source_state_codes=dict(short=0, train=1, heldout_parent=2, k710_overlap=3),
                  counts=dict(source_videos=size, short_source_videos=int(counts[0]), train_source_videos=int(counts[1]),
                              heldout_parent_source_videos=int(counts[2]), k710_overlap_source_videos=int(counts[3]),
                              k710_excluded_youtube_ids=len(exclusions)),
                  artifacts_sha256={name: sha256(output / name) for name in artifacts},
                  inputs=dict(catalog=str(catalog_path), catalog_sha256=sha256(catalog_path),
                              global_audit=str(audit_path), global_audit_sha256=sha256(audit_path),
                              k710_metadata=str(Path(k710_metadata).resolve()), k710_metadata_sha256=metadata_pins))
    write_json(output / 'split_manifest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--k710-metadata', type=Path, required=True)
    parser.add_argument('--heldout-parents', type=Path)
    parser.add_argument('--validation-array', type=Path)
    parser.add_argument('--holdout-count', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    report = build(args.catalog, args.output, args.k710_metadata, heldout_parents=args.heldout_parents,
                   validation_array=args.validation_array, holdout_count=args.holdout_count, seed=args.seed)
    print(json.dumps(report['counts'], indent=2))


if __name__ == '__main__':
    main()
