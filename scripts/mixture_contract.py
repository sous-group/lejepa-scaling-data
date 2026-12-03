"""Frozen mixture contract shared with the published pretraining loader.

Constants, dtypes, quota rounding, and the schedule are copied unchanged from
its CPU-only sampling module. This module has no training-time dependencies.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

NAMES = ('bvd', 'pe', 'k710', 'ssv2')
WEIGHTS = (70, 15, 10, 5)
GLOBAL_BATCH = 1024
WARMUP_UPDATES = 9330
BVD_PASSES = 2
SLOT_FRAMES = 64
CLIP_FRAMES = 16
MASK = (1 << 64) - 1
MANIFEST_FORMAT = 'video_mix_8s_v1'
SOURCE_DTYPE = np.dtype([('source', '<u4'), ('shard', '<u2'), ('row', '<u4'),
                         ('frames', '<u4'), ('blobs', '<u2')])
WINDOW_DTYPE = np.dtype(SOURCE_DTYPE.descr + [('start', '<u4')])
# Manifest entries whose paths point at indexes shipped beside the manifest.
LOCAL_INDEX_KEYS = ('sources', 'slots', 'validation')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def mix64(value):
    """SplitMix64 finalizer; the single hash behind every sampling decision."""
    value = (int(value) + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


# --------------------------------------------------------------------------
# Quotas and exposure clock
# --------------------------------------------------------------------------

def cumulative_draws(completed_batches):
    """Largest-remainder cumulative quotas; exact 70/15/10/5 every five batches."""
    if int(completed_batches) != completed_batches or completed_batches < 0:
        raise ValueError('global batch number must be a nonnegative integer')
    total = int(completed_batches) * GLOBAL_BATCH
    counts = [total * weight // 100 for weight in WEIGHTS]
    order = sorted(range(4), key=lambda s: (-(total * WEIGHTS[s] % 100), s))
    for source in order[:total - sum(counts)]:
        counts[source] += 1
    return tuple(counts)


def batch_quotas(batch):
    return tuple(b - a for a, b in zip(cumulative_draws(batch), cumulative_draws(batch + 1)))


def updates_for_bvd_draws(draws):
    """Smallest update count whose cumulative BVD draws reach ``draws``."""
    if draws <= 0:
        return 0
    per_hundred = GLOBAL_BATCH * WEIGHTS[0]
    low, high = 0, (int(draws) * 100 + per_hundred - 1) // per_hundred + 1
    while low < high:
        middle = (low + high) // 2
        if cumulative_draws(middle)[0] >= draws:
            high = middle
        else:
            low = middle + 1
    return low


def schedule(bvd_slots):
    """Two BVD passes (warmup included) plus ceil(main / 10) linear cooldown."""
    milestones = []
    for epoch in ('0.25', '0.5', '1', '1.5', '2'):
        target = Fraction(epoch) * int(bvd_slots)
        target_draws = (target.numerator + target.denominator - 1) // target.denominator
        step = updates_for_bvd_draws(target_draws)
        milestones.append(dict(epoch=float(epoch), label='bvd-' + epoch, step=step,
                               bvd_draws=cumulative_draws(step)[0], probe=epoch != '0.25'))
    main = milestones[-1]['step']
    cooldown = (main + 9) // 10
    return dict(bvd_slots=int(bvd_slots), bvd_passes=BVD_PASSES, steps_per_epoch=updates_for_bvd_draws(bvd_slots),
                main_steps=main, warmup_steps=WARMUP_UPDATES, decay_steps=cooldown,
                total_steps=main + cooldown, milestones=milestones,
                warmup_in_main_phase=True,
                boundary_policy='first complete batch reaching BVD slot target')



def resolve_manifest_path(value, root):
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def load_manifest(path, expected_sha256=None, verify=True):
    """Read the frozen manifest; resolve shipped index paths relative to it.

    ``verify`` re-hashes every pinned input (shipped indexes and the external
    raw-data catalogs/splits they were derived from).  The compute-node
    bootstrap does this once per job; planning passes ``verify=False``.
    """
    path = Path(path).resolve()
    identity = sha256(path)
    if expected_sha256 and identity != expected_sha256:
        raise RuntimeError('frozen video_mix_8s manifest changed')
    manifest = json.loads(path.read_text())
    if manifest['format'] != MANIFEST_FORMAT or manifest['weights'] != list(WEIGHTS):
        raise ValueError('unsupported mixture manifest')
    root = path.parent
    for source in manifest['sources']:
        for key in LOCAL_INDEX_KEYS:
            source[key] = str(resolve_manifest_path(source[key], root))
    manifest['sha256'] = {str(resolve_manifest_path(name, root)): digest
                          for name, digest in manifest['sha256'].items()}
    if tuple(s['name'] for s in manifest['sources']) != NAMES:
        raise ValueError('source order must be BVD/PE/K710/SSv2')
    if manifest['frames'] != CLIP_FRAMES or manifest['slot_frames'] != SLOT_FRAMES:
        raise ValueError('frozen manifest frame contract changed')
    if verify:
        for filename, digest in manifest['sha256'].items():
            if sha256(filename) != digest:
                raise RuntimeError('frozen input/index changed: ' + filename)
    return manifest, identity
