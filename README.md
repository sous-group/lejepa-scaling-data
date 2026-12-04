# LeVJEPA Scaling Data

Video-to-Lance conversion tools for BVD-V-55M, Kinetics-710, PE-Video, and
Something-Something V2 (SSv2), used in the
[LeVJEPA scaling project](https://github.com/sous-group/lejepa-scaling).

Paper: [Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning](https://arxiv.org/abs/2612.06223).

The converters write H.264 video, metadata, and indexes to Lance. Finalizers
check the completed parts and publish catalogs and audit records. Source
videos and converted datasets are not included.

## Installation

Use Python 3.12 and a PyAV/FFmpeg build with `libx264` and VP9 decoding.
Clone into a directory named `levjepa-lance`: the K710 and SSv2 Slurm scripts
check that directory name.

```bash
git clone https://github.com/sous-group/lejepa-scaling-data.git levjepa-lance
cd levjepa-lance
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Run commands below from the repository root. `scripts/run_python.sh` and the
Slurm wrappers use `.venv/bin/python`; set
`LEVJEPA_LANCE_PYTHON=/path/to/your/python` to select another interpreter.

The recorded dependencies include `av==18.1.0`, which was
[yanked for an audio-decoding double-free](https://pypi.org/project/av/18.1.0/).
The pin is preserved for reproducibility; test a patched version before using
it for new processing runs.

## Storage format

All four converters store one 8-fps stream per source, resize the short edge
to 384 pixels, and encode `yuv420p` with `libx264 medium` and no B-frames.
The metadata records a 16-fps reference rate with stride 2 and
`temporal_phase=0`. Use stride 1 when reading the stored 8-fps video.

| Dataset | Frames per row | Payload | Encoding |
| --- | --- | --- | --- |
| K710 | 64 per source clip; repeat the last frame if short | MP4 in `video_blob` | CRF 18, closed GOP 4 |
| PE-Video / SSv2 | Consecutive 64-frame rows; pad the last row | MP4 in `video_blob` | CRF 18, closed GOP 4 |
| BVD-V-55M | 64-frame target, 96-frame maximum; no padding | Annex-B H.264 in `h264` | CRF 23, closed GOP 8 |

Lance uses data storage version 2.2 and Blob v2 columns with a 512 MiB packed
blob limit. BVD also stores `offsets`, `pts`, and `keyframes` for reads
starting at the keyframe before a requested clip.

### BVD timing and sampling

BVD selects the nearest source frame from its presentation timestamp (PTS),
using adjacent timestamp midpoints to handle variable frame rates. It emits
64 frames while more than 96 remain, then keeps the final 1–96 frames:

| Resampled length | Output row lengths |
| ---: | --- |
| 80 frames | 80 |
| 160 frames | 64, 96 |
| 168 frames | 64, 64, 40 |

Every resampled frame appears once. A source shorter than the 16-frame
training context remains in the converted data and needs filtering or padding
in the loader. Split training and validation by `parent_video_id` to keep
scenes from the same original video together.

[`bvd_epoch_sampling.py`](scripts/bvd_epoch_sampling.py) assigns
`ceil(source_frames / 80)` logical clips per source and rotates eligible
physical rows by epoch. Include the logical slot and epoch in the crop seed
when integrating this helper into a loader.

## Inputs

K710, PE-Video, and SSv2 require manifests from the download or extraction
step. These manifests fix the source order and selection; the converters do
not generate them from a directory of videos.

| Dataset | Expected files below its root |
| --- | --- |
| BVD-V-55M | `data/*.tar`, containing videos and their source JSON |
| K710 | `metadata/archives.tsv`, `metadata/selection/{k400,k600,k700}.tsv`, `full/raw_archives/*.tar.gz` |
| PE-Video | `full/manifests/shards.json`, `full/raw/{train,extended}/*.tar` |
| SSv2 | `full/manifests/train.tsv`, `full/raw_videos/<video-id>.webm` |

PE-Video uses the `train` and `extended` splits and excludes `test`.
The default work units are one archive for K710 or PE-Video and 500 videos
for SSv2. Counts and manifest formats are checked by the corresponding
[`build_*` scripts](scripts/).

## Conversion

To convert all locally downloaded BVD TARs and finalize their output:

```bash
scripts/run_python.sh scripts/build_bvd_video_lance.py \
  --root /path/to/your/data/bvd-v-55m --workers 2
```

For a larger BVD conversion, run the same script with `--prepare-only`, then
`--index N` for each TAR, and finally `--finalize-only`. Preparation freezes
`source_manifest.json`. If `download_manifest.json` is present, it also
checks the downloaded sizes and hashes and writes `download_complete.json`.
Ordinary conversion keeps the source TARs and reuses verified completed parts.

The following commands convert work unit 0 for the other datasets. Repeat
for every index in the input manifests:

```bash
scripts/run_python.sh scripts/build_k710_video_lance_shard.py \
  --root /path/to/your/data/k710 --index 0 --workers 8

scripts/run_python.sh scripts/build_pe_video_full_video_lance_shard.py \
  --root /path/to/your/data/pe_video --index 0 --workers 8

scripts/run_python.sh scripts/build_ssv2_full_video_lance_shard.py \
  --root /path/to/your/data/ssv2 --index 0 --workers 8
```

Once all expected parts are complete, run the corresponding finalizer:

```bash
scripts/run_python.sh scripts/finalize_k710_video_lance.py \
  --root /path/to/your/data/k710

scripts/run_python.sh scripts/finalize_pe_video_full_video_lance.py \
  --root /path/to/your/data/pe_video

scripts/run_python.sh scripts/finalize_ssv2_full_video_lance.py \
  --root /path/to/your/data/ssv2
```

Workers check source identity, codec properties, Lance metadata, and blob
hashes before atomically publishing a part. Finalizers require the complete
expected source set.

## Slurm

The wrappers retain the original `amd-mi355x` partition and resource requests.
Replace `/path/to/your/...` and `node_name...` placeholders and check the
partition and resources before submission. Some scripts expect the Slurm
executables under `/path/to/your/slurm/bin`.

Set the data roots, then submit the conversion arrays and their dependent
finalizers:

```bash
export K710_ROOT=/path/to/your/data/k710
export PE_VIDEO_ROOT=/path/to/your/data/pe_video
export SSV2_ROOT=/path/to/your/data/ssv2

slurm/submit_k710_full_video_lance.sh
slurm/submit_pe_video_full_video_lance.sh
slurm/submit_ssv2_full_video_lance.sh
```

K710 accepts two optional downloader job IDs; PE-Video and SSv2 each accept
one preparation job ID. The wrappers also expose output locations, worker
counts, thread counts, and disk reserves through environment variables.

### BVD streaming

[`stream_bvd_video_lance.py`](scripts/stream_bvd_video_lance.py) overlaps
downloads and conversion while limiting staged source data. It appends TARs
to the source manifest in download-plan order. In worker mode, each task
verifies the download, converts the TAR, reads back the output, and verifies
the H.264 hashes and indexed decoding before deleting the staged source and
recording a receipt.

The 20 TB extension wrapper requires an existing download plan, a prepared
BVD source manifest, and a completed conversion prefix to estimate the
source-to-Lance size ratio. After setting `BVD_ROOT` and
`BVD_WORKER_NODELIST` for two to four nodes, inspect the plan:

```bash
slurm/submit_bvd_20tb_stream.sh --dry-run
```

This command queries Slurm, reads Hugging Face metadata, and writes local
planning files. Review those files before submitting:

```bash
slurm/submit_bvd_20tb_stream.sh --submit
```

The default target is 20 TB of estimated Lance output. Waves contain up to
1,000 tasks with `afterok` dependencies between waves. Each task owns one TAR,
requests 16 CPUs and 64 GB, and runs 16 conversion workers. The default
concurrency cap is 16 tasks per allowed node. After all waves finish, the
finalizer checks the receipts and part metadata and publishes the catalog.

To delete sources for an already finalized prefix, explicitly request pruning:

```bash
scripts/run_python.sh scripts/stream_bvd_video_lance.py \
  --root /path/to/your/data/bvd-v-55m \
  --prune-finalized-prefix --delete-source
```

## Outputs and training integration

Output directories below each dataset root:

| Dataset | Directory |
| --- | --- |
| K710 | `full/video_lance_fps8_crf18_gop4_b0/` |
| PE-Video / SSv2 | `full/video_lance_fps8_clip64_crf18_gop4_b0/` |
| BVD-V-55M | `full/video_lance_fps8_flex64max96_ptsnearest_nopad_crf23_gop8_b0_indexed_resize384/` |

Read shard paths and row offsets from `catalog.json`. Check that
`audit/global_audit.json` reports `complete` or `pass` before using a
completed dataset.

### Pretraining indexes

The scaling loader uses indexed H.264 for all four datasets. Keep the BVD
output above. For K710, PE-Video, and SSv2, use the indexed converter below
on raw source clips; the MP4 converters above produce a different format.

Provide one JSON object per line in an ordered source inventory. Paths are
relative to the inventory; each `video_id` must be unique. For example:

```json
{"path": "raw/clip001.mp4", "video_id": "clip001", "split": "train", "label": 0}
```

Use `"archive": "raw/train.tar", "member": "clip001.mp4"` instead of `path`
for archived clips. Only training sources are accepted; PE also accepts
`"split": "extended"`. Labels are optional. Preparation freezes source order
and SHA256 hashes; supplying a `sha256` field avoids hashing during planning.

```bash
scripts/run_python.sh -m scripts.build_pretraining_store \
  --dataset k710 --sources /path/to/your/data/k710/sources.jsonl \
  --output /path/to/your/data/k710/indexed_h264/full --workers 2
```

Repeat with `--dataset pe` and `--dataset ssv2`. Their standard output paths
are `<data-root>/{pe_video,ssv2}/indexed_h264_v6/full/` followed by the BVD
directory name in the table above. Alternatively, choose output directories
and pass `--pe-catalog`, `--ssv2-catalog`, or `--k710-catalog` below.
For parallel conversion, run `--prepare-only`, then `--index N` for every
reported part, and finally `--finalize-only`; each worker uses the same
`--dataset` and `--output`. Completed parts can be reused.

K710 retains its 360-pixel short-edge cap without upscaling and requires
16–96 stored frames per source clip. PE/SSv2 use the BVD 384-pixel, unpadded
64/96-frame encoding core. This does not reproduce historical encoded bytes:
K710 previously used JPEG frame inputs, and the PE/SSv2 encoder environment
also differed.

After finalizing all four catalogs, build profiles, splits, and mixture indexes:

```bash
scripts/run_python.sh -m scripts.prepare_pretraining \
  --data-root /path/to/your/data \
  --output /path/to/your/lejepa-scaling/assets/prepared \
  --bvd-heldout-parents /path/to/your/lejepa-scaling/assets/frozen_full_bvd_e2/provenance/heldout_parent_ids.txt
```

The output directory must be new. K710 overlap exclusion requires
`k710/metadata/selection/{k400,k600,k700}.tsv` with a `youtube_id` column,
`k400_val.csv`, `k700_2020_val.csv`, and `k600_val.txt` below `k710/metadata`.
The CSVs need `youtube_id`; the TXT contains validation video filenames.
These are dataset inputs, not generated model artifacts.

BVD holds out every scene of each selected parent. The supplied parent list
must have 2,048 eligible parents in your catalog. Omit it to create a new,
deterministic split. The original parent-split script was unavailable; this
builder records the chosen policy. `--bvd-validation-array` requires its
adjacent mixture manifest and an identical catalog hash. PE/SSv2 retain the
original 8,192-source holdout and 2,048-source validation selection; K710 holds out
2,048 sources. The schedule and 70/15/10/5 mixture follow the training code.

The command writes `sources.npy`, `slots.npy`, and `validation.npy` for each
dataset, plus `manifest.json` with hashes of the actual inputs and outputs.
Point the training YAML's `data.manifest` to this generated manifest and
update its data paths. Do not reuse historical hashes with newly built data.

## Tests

The unit suite covers timing, BVD chunking and sampling, conversion recovery,
empty robotics videos, and pretraining indexes and parent holdouts. The smoke workflow creates synthetic K710,
PE-Video, and SSv2 inputs and runs their builders and finalizers, including
Lance readback and H.264 decoding.

```bash
scripts/run_python.sh -m unittest discover -s tests -v
scripts/run_python.sh scripts/smoke_all.py \
  --work-dir smoke-results/manual \
  --report smoke-results/manual.json
```

Set `LEJEPA_PRETRAINING_REPO` to a pretraining checkout and
`LEJEPA_PRETRAINING_PYTHON` to its Python interpreter to also test the
unchanged training reader on CPU.

The work directory must not already exist. Its filesystem needs more than
32 GiB free for the K710 builder's capacity check, even though the fixtures
are small. Omit `--work-dir` to use the system temporary directory instead.

CPU unit tests and the smoke workflow passed locally. The original Slurm
pipelines and AMD experiments have not been rerun since cluster access ended.
`test/gpu/` contains historical experiments and recorded results.

## License

Project-owned code uses the [MIT License](LICENSE). Dependencies retain their
upstream licenses. Obtain source datasets under their respective licenses
and access terms.

## Citation

```bibtex
@misc{liu2026scaling,
  title   = {{Scaling Laws for End-to-End LeVJEPA Pretraining: Compute- and Data-Efficient Representation Learning}},
  author  = {Liu, Andy Zeyi and Sun, Haoran and Devre, Yagiz and Kuhn, Lukas and
             Li, Michael and Maes, Lucas and Baker, Lucas and Balestriero, Randall and
             Sous, John},
  year    = {2026},
  eprint  = {2612.06223},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url     = {https://arxiv.org/abs/2612.06223}
}
```
