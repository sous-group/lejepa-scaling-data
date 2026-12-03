"""Build profiles, disjoint splits, and the four-source training manifest on CPU."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import build_bvd_parent_split, build_k710_profile, build_profile_index
from scripts.build_bvd_video_lance import OUTPUT_NAME
from scripts.freeze_video_mix import freeze
from scripts.pretraining_metadata import require


def build(data_root, output, *, catalogs=None, k710_metadata=None, heldout_parents=None,
          validation_array=None, validation_count=2048, holdout_sources=8192):
    root, output = Path(data_root).resolve(), Path(output).resolve()
    defaults = dict(bvd=root / 'bvd-v-55m/full' / OUTPUT_NAME / 'catalog.json',
                    k710=root / 'k710/indexed_h264/full/catalog.json',
                    pe=root / 'pe_video/indexed_h264_v6/full' / OUTPUT_NAME / 'catalog.json',
                    ssv2=root / 'ssv2/indexed_h264_v6/full' / OUTPUT_NAME / 'catalog.json')
    defaults.update({name: Path(value).resolve() for name, value in (catalogs or {}).items() if value is not None})
    require(0 < validation_count <= holdout_sources, 'invalid validation/holdout counts')
    require(all(p.is_file() for p in defaults.values()), 'prepare all four indexed catalogs before building indexes')
    output.mkdir(parents=True, exist_ok=False)
    profiles = {name: output / 'profiles' / name for name in defaults}
    build_bvd_parent_split.build(defaults['bvd'], profiles['bvd'], k710_metadata or root / 'k710/metadata',
                                 heldout_parents=heldout_parents, validation_array=validation_array,
                                 holdout_count=validation_count)
    build_k710_profile.build(defaults['k710'], profiles['k710'])
    for name in ('pe', 'ssv2'):
        profiles[name].mkdir(parents=True)
        report = build_profile_index.build_profile(defaults[name], profiles[name], context_frames=16,
                                                    interval_seconds=10.0, epoch=0)
        build_profile_index.build_split(profiles[name], report, holdout_sources=holdout_sources,
                                         validation_sources=validation_count, seed=0)
    return freeze(output, profiles['bvd'], profiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new directory; manifest.json is written last')
    for name in ('bvd', 'pe', 'k710', 'ssv2'):
        parser.add_argument(f'--{name}-catalog', type=Path, help='override the standard dataset layout')
    parser.add_argument('--k710-metadata', type=Path, help='K710 train selection and official validation metadata')
    parser.add_argument('--bvd-heldout-parents', type=Path, help='preserve an existing parent-level BVD split')
    parser.add_argument('--bvd-validation-array', type=Path, help='preserve windows only with the matching BVD catalog')
    parser.add_argument('--validation-count', type=int, default=2048)
    parser.add_argument('--holdout-sources', type=int, default=8192, help='PE/SSv2 held-out source count')
    args = parser.parse_args()
    manifest = build(args.data_root, args.output,
                     catalogs={name: getattr(args, f'{name}_catalog') for name in ('bvd', 'pe', 'k710', 'ssv2')},
                     k710_metadata=args.k710_metadata, heldout_parents=args.bvd_heldout_parents,
                     validation_array=args.bvd_validation_array, validation_count=args.validation_count,
                     holdout_sources=args.holdout_sources)
    print(json.dumps(dict(manifest=str(args.output.resolve() / 'manifest.json'),
                          sources={s['name']: dict(sources=s['source_count'], slots=s['slot_count'])
                                   for s in manifest['sources']}), indent=2))


if __name__ == '__main__':
    main()
