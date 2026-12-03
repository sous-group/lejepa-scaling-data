"""Freeze the four indexed stores into the pretraining loader's manifest format.

Source membership, slot counts, and validation starts follow the original
offline freezer. Site access receipts and downstream probe artifacts are not
inputs to a new pretraining dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.mixture_contract import NAMES, WEIGHTS, SOURCE_DTYPE, WINDOW_DTYPE, mix64, schedule, sha256
from scripts.pretraining_metadata import catalog_layout, require, source_batches, write_json


def freeze(output, bvd_split, profiles):
    output, bvd_split = Path(output).resolve(), Path(bvd_split).resolve()
    require(not (output / 'manifest.json').exists(), 'manifest already exists')
    output.mkdir(parents=True, exist_ok=True)
    pins = {}

    def name(path):
        path = Path(path).resolve()
        return str(path.relative_to(output)) if path.is_relative_to(output) else str(path)

    def pin(path, expected=None):
        path = Path(path).resolve()
        digest = sha256(path)
        require(not expected or digest == expected, 'input identity changed: ' + str(path))
        pins[name(path)] = digest
        return path

    split = json.loads(pin(bvd_split / 'split_manifest.json').read_text())
    require(split['format'] == 'BVD parent-level source split v1', 'unexpected BVD split contract')
    validation_count = int(split['heldout_parent_videos'])
    for filename, digest in split['artifacts_sha256'].items():
        pin(bvd_split / filename, digest)
    for filename, digest in split['inputs']['k710_metadata_sha256'].items():
        pin(Path(split['inputs']['k710_metadata']) / filename, digest)
    pin(split['inputs']['global_audit'], split['inputs']['global_audit_sha256'])
    sources = []
    for source_name in NAMES:
        target = output / source_name
        target.mkdir(exist_ok=False)
        if source_name == 'bvd':
            catalog_path = pin(split['inputs']['catalog'], split['inputs']['catalog_sha256'])
            catalog, paths = catalog_layout(catalog_path)
            metadata = np.load(bvd_split / 'source_metadata.npy', mmap_mode='r')
            codes = np.load(bvd_split / 'source_split_codes.npy', mmap_mode='r')
            ids = np.flatnonzero(codes == split['source_state_codes']['train'])
            records = np.empty(len(ids), dtype=SOURCE_DTYPE)
            records['source'], records['shard'], records['row'] = ids, metadata['best_shard'][ids], metadata['best_row'][ids]
            records['frames'] = metadata['source_frames'][ids]
            require(not metadata['best_chunk'][ids].any() and np.all(records['frames'] >= 16), 'invalid BVD source start')
            records['blobs'] = 1 + np.maximum(0, (records['frames'].astype(np.int64) - 96 + 63) // 64)
            windows = [json.loads(line) for line in (bvd_split / 'validation_windows.jsonl').read_text().splitlines()]
            validation = np.zeros(len(windows), dtype=WINDOW_DTYPE)
            shard_ids = {s['path']: i for i, s in enumerate(catalog['shards'])}
            for i, window in enumerate(windows):
                validation[i] = (window['source_selection_index'], shard_ids[window['shard']], window['row_index'],
                                 window['encoded_frames'], 1, window['start_frame'])
            excluded = dict(split['counts'])
        else:
            profile_root = Path(profiles[source_name]).resolve()
            report = json.loads(pin(profile_root / 'profile_index.json').read_text())
            old_split = json.loads(pin(profile_root / 'split_manifest.json').read_text())
            catalog_path = pin(report['catalog'], report['catalog_sha256'])
            catalog = json.loads(catalog_path.read_text())
            pin(report['profile_index'], report['profile_index_sha256'])
            pin(profile_root / 'split_index.npz', old_split['split_index_sha256'])
            with np.load(report['profile_index'], allow_pickle=False) as archive:
                profile = {key: archive[key] for key in archive.files}
            with np.load(profile_root / 'split_index.npz', allow_pickle=False) as archive:
                heldout = archive['heldout_source_ids'].copy()
                val_samples = archive['validation_samples'].copy()
            if source_name == 'k710':
                full = np.zeros(len(profile['source_ids']), dtype=SOURCE_DTYPE)
                full['source'], full['shard'], full['row'] = profile['source_ids'], profile['shard_ids'], profile['local_rows']
                full['frames'], full['blobs'] = profile['encoded_frames'], 1
                # Historical K710 catalogs carry their routing index, without a retained TSV.
                for key in ('index', 'plan'):
                    if key in catalog:
                        pin(catalog[key], catalog[key + '_sha256'])
                paths = [str((catalog_path.parent / s['path']).resolve()) for s in catalog['shards']]
            else:
                catalog, paths = catalog_layout(catalog_path)
                full = np.zeros(catalog['source_videos'], dtype=SOURCE_DTYPE)
                for batch, _, _ in source_batches(catalog_path):
                    full[batch['source']] = batch
            selected = (full['frames'] >= 16) & ~np.isin(full['source'], heldout)
            records = full[selected]
            validation = np.zeros(len(val_samples), dtype=WINDOW_DTYPE)
            for i, record in enumerate(val_samples):
                length = int(profile['encoded_frames'][record])
                start = mix64(int(record) + 0x54454D504F52414C) % (length - 16 + 1)
                validation[i] = (profile['source_ids'][record], profile['shard_ids'][record],
                                 profile['local_rows'][record], length, 1, start)
            excluded = dict(heldout_sources=len(heldout), sources_shorter_than_context=int((full['frames'] < 16).sum()))
            require(not np.intersect1d(records['source'], heldout).size, 'held-out source leaked into training')
            require(np.isin(validation['source'], heldout).all(), 'validation is outside the held-out set')
        if 'retained_tsv' in catalog:
            pin(catalog_path.parent / catalog['retained_tsv'], catalog['retained_tsv_sha256'])
        require(len(records) > 0 and len(validation) == validation_count
                and not np.intersect1d(records['source'], validation['source']).size,
                'empty training set or invalid/disjoint validation selection')
        require(all(Path(p).is_dir() for p in paths), 'missing Lance shard')
        require(len(paths) <= 1 << 16 and np.all(records['shard'] < len(paths)), 'invalid shard index')
        counts = (records['frames'].astype(np.int64) + 63) // 64
        cumulative = np.concatenate(([0], counts.cumsum()))
        for filename, array in [('sources.npy', records), ('slots.npy', cumulative), ('validation.npy', validation)]:
            np.save(target / filename, array, allow_pickle=False)
            pin(target / filename)
        sources.append(dict(name=source_name, catalog=str(catalog_path), catalog_sha256=sha256(catalog_path),
                            shard_paths=paths, shard_versions=[int(s.get('version', 1)) for s in catalog['shards']],
                            sources=name(target / 'sources.npy'), slots=name(target / 'slots.npy'),
                            validation=name(target / 'validation.npy'), source_count=len(records),
                            slot_count=int(cumulative[-1]), validation_count=len(validation), exclusions=excluded))
    manifest = dict(format='video_mix_8s_v1', weights=list(WEIGHTS), fps=8, frames=16, slot_frames=64,
                    bvd_parent_split=name(bvd_split), bvd_parent_split_sha256=sha256(bvd_split / 'split_manifest.json'),
                    seed=0, sources=sources, schedule=schedule(sources[0]['slot_count']), sha256=pins,
                    temporal_policy='uniform start in assigned 64-frame slot, bounded by F-16; final short slot shifts backward',
                    queue_policy='six-round Feistel permutation, cycle-walked; fresh key and temporal seed each source pass',
                    provenance='generated from the supplied catalogs and split inputs; not a claim of historical byte identity')
    # Publication marker: a failed scan never leaves a usable manifest.
    write_json(output / 'manifest.json', manifest)
    return manifest
