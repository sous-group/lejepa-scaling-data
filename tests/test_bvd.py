import io
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

from scripts import build_bvd_video_lance as bvd
from scripts import bvd_epoch_sampling
from scripts import build_ssv2_full_video_lance_shard as media
from scripts import download_bvd_subset as downloader
from scripts import indexed_h264
from scripts import stream_bvd_video_lance as stream_bvd


class BvdConversionTest(unittest.TestCase):
    @staticmethod
    def _video_payload(frames: int) -> bytes:
        import av
        import numpy as np

        payload = io.BytesIO()
        with av.open(payload, "w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=24)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for index in range(frames):
                image = np.empty((48, 64, 3), dtype=np.uint8)
                image[:, :, 0] = index % 256
                image[:, :, 1] = (index * 3) % 256
                image[:, :, 2] = (index * 7) % 256
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return payload.getvalue()

    @staticmethod
    def _sidecar(*, parent: str, scene: int, duration: float) -> bytes:
        return (json.dumps(
            {
                "id": parent,
                "webpage_url": f"https://www.youtube.com/watch?v={parent}",
                "scene_index": scene,
                "start_time": scene * 100.0,
                "end_time": scene * 100.0 + duration,
                "duration": duration,
            }
        ) + "\n").encode("utf-8")

    def test_flexible_nopad_full_coverage_parent_metadata_and_resume(self):
        import lance
        import pyarrow as pa

        # Two seconds -> 16 stored frames. Ten seconds -> one natural 80-frame
        # row rather than a 64+16 split. A 15-frame source is retained as-is even
        # though the default context-16 loader must filter it. Nothing is padded.
        payloads = (
            self._video_payload(48),
            self._video_payload(240),
            self._video_payload(45),
        )
        sidecars = (
            self._sidecar(parent="parent-a", scene=0, duration=2.0),
            self._sidecar(parent="parent-a", scene=1, duration=10.0),
            self._sidecar(parent="parent-b", scene=0, duration=1.875),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            for shard, payload, sidecar in zip(
                ("0001", "0002", "0003"), payloads, sidecars, strict=True
            ):
                with tarfile.open(root / "data" / f"{shard}.tar", "w") as bundle:
                    for name, data in (
                        ("nested/clip.mp4", payload),
                        ("nested/clip.json", sidecar),
                    ):
                        member = tarfile.TarInfo(name)
                        member.size = len(data)
                        bundle.addfile(member, io.BytesIO(data))
            planned_files = []
            for archive in sorted((root / "data").glob("*.tar")):
                digest = media.sha256_file(archive)
                planned_files.append(
                    {
                        "rfilename": str(archive.relative_to(root)),
                        "blobId": digest,
                        "size": archive.stat().st_size,
                        "lfs": {
                            "sha256": digest,
                            "size": archive.stat().st_size,
                            "pointerSize": 128,
                        },
                    }
                )
            downloader.atomic_json(
                root / "download_manifest.json",
                {
                    "format": "LeVJEPA frozen BVD-V-55M download plan v1",
                    "repository": downloader.REPOSITORY,
                    "revision": "test-revision",
                    "selection": "test fixture",
                    "target_bytes": sum(item["size"] for item in planned_files),
                    "selected_bytes": sum(item["size"] for item in planned_files),
                    "files": planned_files,
                },
            )
            command = [
                sys.executable,
                str(Path(bvd.__file__)),
                "--root",
                str(root),
                "--workers",
                "1",
            ]
            subprocess.run(
                command + ["--prepare-only"],
                check=True,
                capture_output=True,
                text=True,
            )
            output = root / "full" / bvd.OUTPUT_NAME
            premature = subprocess.run(
                command + ["--finalize-only"], capture_output=True, text=True
            )
            self.assertNotEqual(premature.returncode, 0)
            self.assertFalse((output / "catalog.json").exists())
            alternate_archive = root / "node-local" / "0001.tar"
            alternate_archive.parent.mkdir()
            shutil.copy2(root / "data/0001.tar", alternate_archive)
            for index in (2, 1, 0):
                arguments = ["--index", str(index)]
                if index == 0:
                    arguments.extend(("--source-archive", str(alternate_archive)))
                subprocess.run(
                    command + arguments,
                    check=True,
                    capture_output=True,
                    text=True,
                )
            self.assertFalse((output / "catalog.json").exists())
            subprocess.run(
                command + ["--finalize-only"],
                check=True,
                capture_output=True,
                text=True,
            )
            audit = json.loads((output / "audit/global_audit.json").read_text())
            self.assertEqual(audit["source_videos"], 3)
            self.assertEqual(audit["records"], 3)
            self.assertEqual(audit["padded_blobs"], 0)
            self.assertEqual(audit["padded_source_videos"], 0)
            self.assertEqual(audit["blob_decoded_rows"], 3)
            self.assertEqual(audit["physical_blob_frames"], "variable")
            self.assertEqual(audit["physical_blob_target_frames"], 64)
            self.assertEqual(audit["physical_blob_max_frames"], 96)
            self.assertEqual(audit["source_chunk_target_frames"], 64)
            self.assertEqual(audit["source_chunk_max_frames"], 96)
            self.assertEqual(audit["source_chunk_target_seconds"], 8)
            self.assertEqual(audit["source_chunk_max_seconds"], 12)
            self.assertEqual(audit["minimum_blob_frames"], 15)
            self.assertEqual(audit["maximum_blob_frames"], 80)
            self.assertEqual(audit["source_logical_frames_8fps"], 111)
            self.assertEqual(audit["encoded_frames"], 111)
            self.assertEqual(audit["omitted_source_frames"], 0)
            self.assertEqual(audit["logical_training_clips"], 2)
            self.assertEqual(audit["default_training_context_frames"], 16)
            self.assertEqual(audit["blobs_shorter_than_default_context"], 1)
            self.assertFalse(list(output.rglob("annotations*")))
            rows = bvd.read_rows(output / "retained.tsv")
            self.assertEqual(len({r["video_id"] for r in rows}), 3)
            self.assertEqual(
                [int(r["selection_index"]) for r in rows],
                [
                    bvd.selection_index(0, 0),
                    bvd.selection_index(1, 0),
                    bvd.selection_index(2, 0),
                ],
            )
            self.assertEqual(
                [int(r["source_chunk_index"]) for r in rows], [0, 0, 0]
            )
            self.assertEqual(
                [int(r["source_video_chunk_count"]) for r in rows],
                [1, 1, 1],
            )
            self.assertEqual(
                [int(r["encoded_frames"]) for r in rows], [16, 80, 15]
            )
            self.assertEqual(
                [int(r["source_chunk_natural_frames"]) for r in rows],
                [16, 80, 15],
            )
            self.assertTrue(all(int(r["padding_frames"]) == 0 for r in rows))
            self.assertEqual(
                [int(r["source_chunk_start_frame"]) for r in rows], [0, 0, 0]
            )
            self.assertEqual(
                [r["parent_video_id"] for r in rows],
                ["parent-a", "parent-a", "parent-b"],
            )
            self.assertTrue(all(r["chunking_policy"] == bvd.CHUNKING_POLICY for r in rows))
            self.assertTrue(
                all(r["resampling_policy"] == bvd.RESAMPLING_POLICY for r in rows)
            )
            ds = lance.dataset(str(output / rows[0]["shard"]))
            self.assertEqual(ds.schema.metadata[b"format"], bvd.FORMAT.encode())
            self.assertEqual(ds.schema.field("selection_index").type, pa.int64())
            self.assertIn("h264", ds.schema.names)
            self.assertNotIn("video_blob", ds.schema.names)
            self.assertIn("offsets", ds.schema.names)
            self.assertIn("pts", ds.schema.names)
            self.assertIn("keyframes", ds.schema.names)
            self.assertIn("parent_video_id", ds.schema.names)
            self.assertIn("source_scene_id", ds.schema.names)
            self.assertIn("source_chunk_start_frame", ds.schema.names)

            # The 80-frame row can be fetched as only its final GOP-aligned
            # compressed range, without reading the complete Annex-B payload.
            full_row = rows[1]
            full_ds = lance.dataset(str(output / full_row["shard"]))
            local_row = int(full_row["row_index"])
            metadata = full_ds.take(
                [local_row],
                columns=[
                    "encoded_frames",
                    "width",
                    "height",
                    "offsets",
                    "pts",
                    "keyframes",
                ],
            ).to_pylist()[0]
            self.assertEqual(
                min(int(metadata["width"]), int(metadata["height"])), 384
            )
            handle = full_ds.take_blobs("h264", indices=[local_row])[0]
            try:
                clip = indexed_h264.indexed_clip(
                    handle, metadata, 64, frames=16, stride=1
                )
            finally:
                handle.close()
            self.assertEqual(clip.packet_pts.tolist(), list(range(64, 80)))
            self.assertEqual(clip.target_pts.tolist(), list(range(64, 80)))
            self.assertLess(clip.read_bytes, int(full_row["video_bytes"]))
            self.assertEqual(
                media.lance_schema().metadata[b"format"], media.FORMAT.encode()
            )
            prune = stream_bvd.prune_finalized_prefix(root)
            self.assertEqual(prune["deleted_files"], 3)
            self.assertFalse(list((root / "data").glob("*.tar")))
            for index in range(3):
                self.assertTrue(
                    stream_bvd.valid_receipt(
                        root,
                        index,
                        json.loads((output / "source_manifest.json").read_text())[
                            "files"
                        ][index],
                    )
                )
            streamed_audit = stream_bvd.finalize_verified_receipts(root)
            self.assertEqual(streamed_audit["completed_parts"], 3)
            self.assertEqual(streamed_audit["records"], 3)
            self.assertEqual(streamed_audit["encoded_frames"], 111)
            self.assertIn("receipt-bound", streamed_audit["finalization_verification"])
            # Existing completed parts remain resumable and fully verifiable
            # after their source TARs have been safely pruned.
            subprocess.run(
                command + ["--index", "0"],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                command + ["--verify-index", "0"],
                check=True,
                capture_output=True,
                text=True,
            )
            prepared_plan = json.loads(
                (root / "download_manifest.json").read_text()
            )
            prepared_source = json.loads(
                (output / "source_manifest.json").read_text()
            )["files"][0]
            stream_bvd.write_committed_source(
                root, prepared_plan, 0, prepared_source
            )
            subprocess.run(
                command
                + [
                    "--verify-index",
                    "0",
                    "--source-entry",
                    str(stream_bvd.committed_source_path(root, 0)),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                command + ["--finalize-only"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                json.loads((output / "audit/global_audit.json").read_text()), audit
            )

    def test_download_plan_extension_is_append_only(self):
        def entry(index: int, size: int) -> dict[str, object]:
            digest = f"{index:064x}"
            return {
                "rfilename": f"data/{index:04d}.tar",
                "blobId": digest,
                "size": size,
                "lfs": {"sha256": digest, "size": size, "pointerSize": 128},
            }

        entries = [entry(0, 10), entry(1, 20), entry(2, 30)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = downloader.build_plan(
                entries, revision="revision", target_bytes=25
            )
            downloader.atomic_json(root / "download_manifest.json", prefix)
            with mock.patch.object(downloader, "remote_entries", return_value=entries):
                extended = downloader.create_plan(
                    root,
                    revision="revision",
                    target_bytes=60,
                    authentication="unused",
                    extend=True,
                )
            self.assertEqual(len(prefix["files"]), 2)
            self.assertEqual(len(extended["files"]), 3)
            self.assertEqual(extended["files"][:2], prefix["files"])
            self.assertTrue(
                (root / "manifests/download_manifest_prefix_0002.json").is_file()
            )

            changed = [entry(0, 11), entry(1, 20), entry(2, 30)]
            with mock.patch.object(downloader, "remote_entries", return_value=changed):
                with self.assertRaisesRegex(RuntimeError, "exact prefix"):
                    downloader.create_plan(
                        root,
                        revision="revision",
                        target_bytes=61,
                        authentication="unused",
                        extend=True,
                    )

    def test_streaming_inventory_batches_manifest_without_rehashing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            planned = []
            for index in range(3):
                archive = root / "data" / f"{index:04d}.tar"
                with tarfile.open(archive, "w") as bundle:
                    payload = f"video-{index}".encode()
                    member = tarfile.TarInfo(f"{index:04d}.mp4")
                    member.size = len(payload)
                    bundle.addfile(member, io.BytesIO(payload))
                digest = media.sha256_file(archive)
                planned.append(
                    {
                        "rfilename": str(archive.relative_to(root)),
                        "blobId": digest,
                        "size": archive.stat().st_size,
                        "lfs": {
                            "sha256": digest,
                            "size": archive.stat().st_size,
                            "pointerSize": 128,
                        },
                    }
                )
            plan = {
                "format": "LeVJEPA frozen BVD-V-55M download plan v1",
                "repository": downloader.REPOSITORY,
                "revision": "test-revision",
                "files": planned,
            }
            downloader.atomic_json(root / "download_manifest.json", plan)
            first = bvd.inventory_archive(
                root, root / planned[0]["rfilename"], global_start=0
            )
            output = root / "full" / bvd.OUTPUT_NAME
            media.atomic_bytes(
                output / "source_manifest.json",
                media.canonical_json(
                    {
                        "repository": downloader.REPOSITORY,
                        "scope": "test prefix",
                        "source_videos": 1,
                        "files": [first],
                    }
                ),
            )

            # Download verification already supplied these digests. Inventory
            # must only enumerate TAR members, not reread each TAR for SHA-256.
            with mock.patch.object(
                media, "sha256_file", side_effect=AssertionError("rehash")
            ):
                stream_bvd.write_inventory(root, plan, 1)
                stream_bvd.write_inventory(root, plan, 2)
            source = stream_bvd.commit_ready_inventories(
                root, plan, 1, batch_end_exclusive=3
            )
            self.assertEqual(source["path"], "data/0001.tar")
            manifest = json.loads(
                (output / "source_manifest.json").read_text()
            )
            self.assertEqual(len(manifest["files"]), 3)
            self.assertEqual(
                [entry["global_start"] for entry in manifest["files"]],
                [0, 1, 2],
            )
            self.assertEqual(
                len(list((root / "streaming/manifest_commits").glob("*.json"))),
                1,
            )
            self.assertFalse(
                (root / "manifests/source_manifest_prefix_0001.json").exists()
            )
            for index in (1, 2):
                self.assertEqual(
                    stream_bvd.load_committed_source(root, plan, index),
                    manifest["files"][index],
                )

            # A crash may occur after the global manifest and some compact
            # entries are durable but before the cursor advances.  Retrying
            # the cursor index must repair that state instead of returning
            # early and leaving every later worker blocked.
            cursor = stream_bvd.load_json(stream_bvd.manifest_cursor_path(root))
            cursor.update(files=1, source_videos=1)
            downloader.atomic_json(stream_bvd.manifest_cursor_path(root), cursor)
            self.assertEqual(
                stream_bvd.commit_ready_inventories(
                    root, plan, 1, batch_end_exclusive=3
                ),
                manifest["files"][1],
            )
            self.assertEqual(
                stream_bvd.load_json(stream_bvd.manifest_cursor_path(root))["files"],
                3,
            )

    def test_flexible_partition_examples_and_exhaustive_invariants(self):
        examples = {
            4: [4],
            8: [8],
            9: [9],
            10: [10],
            11: [11],
            12: [12],
            13: [8, 5],
            14: [8, 6],
            15: [8, 7],
            16: [8, 8],
            17: [8, 9],
            18: [8, 10],
            19: [8, 11],
            20: [8, 12],
            21: [8, 8, 5],
            22: [8, 8, 6],
            23: [8, 8, 7],
            24: [8, 8, 8],
            25: [8, 8, 9],
            28: [8, 8, 12],
            29: [8, 8, 8, 5],
        }
        for seconds, expected_seconds in examples.items():
            self.assertEqual(
                bvd.flexible_block_lengths(seconds * 8),
                [value * 8 for value in expected_seconds],
            )
        frame_examples = {
            64: [64],
            80: [80],
            96: [96],
            97: [64, 33],
            128: [64, 64],
            160: [64, 96],
            161: [64, 64, 33],
        }
        for frames, expected in frame_examples.items():
            self.assertEqual(bvd.flexible_block_lengths(frames), expected)
        with self.assertRaises(ValueError):
            bvd.flexible_block_lengths(0)
        for frames in range(1, 20_001):
            blocks = bvd.flexible_block_lengths(frames)
            self.assertEqual(sum(blocks), frames)
            self.assertTrue(all(1 <= length <= 96 for length in blocks))
            self.assertTrue(all(length == 64 for length in blocks[:-1]))
            if len(blocks) > 1:
                self.assertTrue(33 <= blocks[-1] <= 96)

    def test_epoch_sampling_preserves_budget_and_rotates_all_eligible_rows(self):
        frame_counts = set(range(16, 1_001))
        frame_counts.update(range(1_024, 20_001, 257))
        frame_counts.update({64, 80, 81, 96, 97, 128, 160, 161, 20_000})
        for frames in sorted(frame_counts):
            blocks = bvd.flexible_block_lengths(frames)
            desired = bvd_epoch_sampling.clips_per_source(frames)
            selections = [
                bvd_epoch_sampling.epoch_row_positions(
                    blocks,
                    source_selection_index=17,
                    epoch=epoch,
                )
                for epoch in range(len(blocks))
            ]
            self.assertTrue(all(len(selected) == desired for selected in selections))
            self.assertEqual(
                set().union(*(set(selected) for selected in selections)),
                set(range(len(blocks))),
            )
        self.assertEqual(
            bvd_epoch_sampling.epoch_row_positions(
                [15], source_selection_index=0, epoch=0
            ),
            [],
        )
        # A 10--12 second source is one row but still supplies two logical
        # samples; the loader must include logical slot and epoch in crop seeds.
        self.assertEqual(
            bvd_epoch_sampling.epoch_row_positions(
                [96], source_selection_index=0, epoch=0
            ),
            [0, 0],
        )

    def test_pts_midpoint_resampling_handles_irregular_timestamps(self):
        import av
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "irregular.mp4"
            with av.open(str(path), "w") as container:
                stream = container.add_stream(
                    "libx264",
                    rate=8,
                    options={
                        "crf": "0",
                        "x264-params": "bframes=0:keyint=8:scenecut=0",
                    },
                )
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                for pts, value in zip(
                    [0, 1, 6, 7], [16, 64, 128, 224], strict=True
                ):
                    frame = av.VideoFrame.from_ndarray(
                        np.full((48, 64, 3), value, dtype=np.uint8),
                        format="rgb24",
                    )
                    frame.pts = pts
                    frame.time_base = Fraction(1, 8)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)

            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                source = [
                    (
                        float(frame.pts * stream.time_base),
                        float(frame.to_ndarray(format="rgb24").mean()),
                    )
                    for frame in container.decode(stream)
                ]
            rows = bvd.process_source(
                path,
                video_id="vfr",
                source_selection_index=0,
                source_shard="test",
                source_member="irregular.mp4",
                metadata={
                    "parent_video_id": "parent-vfr",
                    "source_scene_duration_seconds": 1.0,
                    "source_scene_end_seconds": 1.0,
                },
            )
            actual = []
            for row in rows:
                with av.open(io.BytesIO(row["payload"]), format="h264") as container:
                    actual.extend(
                        float(frame.to_ndarray(format="rgb24").mean())
                        for frame in container.decode(container.streams.video[0])
                    )
            expected = [
                min(source, key=lambda item: abs(item[0] - index / 8))[1]
                for index in range(8)
            ]
            self.assertEqual([row["encoded_frames"] for row in rows], [8])
            self.assertTrue(rows[0]["source_irregular_timestamps"])
            np.testing.assert_allclose(actual, expected, atol=3.0)

    def test_flexible_chunk_contract_is_contiguous_bounded_and_unpadded(self):
        parameters = bvd.production_parameters()
        self.assertEqual(parameters["physical_blob_frames"], "variable")
        self.assertEqual(parameters["physical_blob_target_frames"], 64)
        self.assertEqual(parameters["physical_blob_max_frames"], 96)
        self.assertEqual(parameters["source_chunk_target_frames"], 64)
        self.assertEqual(parameters["source_chunk_max_frames"], 96)
        self.assertEqual(parameters["minimum_encoded_phase_frames"], 1)
        self.assertEqual(parameters["maximum_encoded_phase_frames"], 96)
        self.assertEqual(parameters["short_chunk_padding"], "none")
        self.assertEqual(parameters["source_chunking_policy"], bvd.CHUNKING_POLICY)
        self.assertEqual(
            parameters["source_resampling_policy"], bvd.RESAMPLING_POLICY
        )
        self.assertEqual(parameters["source_split_key"], "parent_video_id")
        self.assertEqual(parameters["default_training_context_frames"], 16)
        self.assertEqual(parameters["crf"], 23)
        self.assertEqual(parameters["gop"], 8)
        self.assertEqual(parameters["bframes"], 0)
        self.assertEqual(parameters["resize_short_edge"], 384)
        self.assertIn("exactly 384", parameters["resize_policy"])
        self.assertIn("resize384", bvd.DATASET)
        self.assertIn("resize384", bvd.OUTPUT_NAME)
        self.assertEqual(parameters["payload_column"], "h264")
        self.assertEqual(parameters["index_columns"], ["offsets", "pts", "keyframes"])
        self.assertEqual(parameters["container"], "raw Annex-B H.264")
        self.assertIn("every resampled frame", parameters["source_frame_coverage"])
        self.assertEqual(bvd.target_shape(320, 240), (512, 384))
        width, height = bvd.target_shape(853, 480)
        self.assertEqual((width, height), (682, 384))
        self.assertEqual(bvd.target_shape(240, 320), (384, 512))
        for source in range(10):
            indexes = [bvd.selection_index(source, chunk) for chunk in range(10)]
            self.assertEqual(indexes, sorted(indexes))
            self.assertEqual(len(indexes), len(set(indexes)))


if __name__ == "__main__":
    unittest.main()
