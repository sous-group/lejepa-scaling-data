import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts import robotics_video_lance as robotics
from scripts import stream_robotics_video_lance as streaming


class RoboticsEmptyVideoTest(unittest.TestCase):
    @staticmethod
    def video_payload(frames=48):
        import av
        import numpy as np

        output = io.BytesIO()
        with av.open(output, "w", format="mp4") as container:
            stream = container.add_stream("libx264", rate=24)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            stream.thread_count = 1
            for index in range(frames):
                frame = av.VideoFrame.from_ndarray(
                    np.full((48, 64, 3), index % 256, dtype=np.uint8), format="rgb24"
                )
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return output.getvalue()

    def fixture(self, directory, payloads):
        base = Path(directory)
        root = base / "corpus"
        root.mkdir()
        raw = base / "raw"
        raw.mkdir()
        archive = raw / "source.tar"
        with tarfile.open(archive, "w") as bundle:
            for index, payload in enumerate(payloads):
                member = tarfile.TarInfo(f"episode/videos/{index}.mp4")
                member.size = len(payload)
                bundle.addfile(member, io.BytesIO(payload))
        plan = {
            "dataset": "agibot_world_beta",
            "repository": "fixture",
            "revision": "fixture-revision",
            "files": [{
                "index": 0,
                "kind": "hf_tar",
                "rfilename": "observations/source.tar",
                "bytes": archive.stat().st_size,
                "sha256": robotics.media.sha256_file(archive),
            }],
        }
        plan_path = root / "plan.json"
        plan_path.write_bytes(robotics.media.canonical_json(plan))
        plan_hash = robotics.media.sha256_file(plan_path)
        return root, raw, plan, plan_path, plan_hash

    def convert(self, fixture):
        root, raw, plan, plan_path, plan_hash = fixture
        return robotics.convert_part(
            root=root, plan=plan, plan_sha256=plan_hash,
            index=0, media_root=raw, workers=1,
        )

    def test_empty_member_is_audited_without_renumbering_valid_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(directory, [self.video_payload(), b"", self.video_payload(72)])
            root, raw, plan, plan_path, plan_hash = fixture
            state = self.convert(fixture)
            self.assertEqual(state["input_source_videos"], 3)
            self.assertEqual(state["source_videos"], 2)
            self.assertEqual(state["rejected_source_videos"], 1)
            part = robotics.part_path(root, 0)
            rows = robotics.bvd.read_rows(part / "retained.tsv")
            self.assertEqual([int(row["source_selection_index"]) for row in rows], [0, 2])
            self.assertEqual([int(row["encoded_frames"]) for row in rows], [16, 24])
            rejected = json.loads((part / "rejected_sources.json").read_text())
            self.assertEqual(rejected[0]["source_member"], "episode/videos/1.mp4")
            self.assertEqual(rejected[0]["reason"], "empty_mp4")
            self.assertEqual(rejected[0]["source_video_bytes"], 0)
            self.assertEqual(self.convert(fixture), state)
            streaming.write_receipt(root, plan, plan_hash, 0, state)
            self.assertTrue(streaming.valid_receipt(root, plan, plan_hash, 0))
            audit = robotics.finalize(root, plan_path)
            self.assertEqual(audit["input_source_videos"], 3)
            self.assertEqual(audit["source_videos"], 2)
            self.assertEqual(audit["rejected_source_videos"], 1)
            output = robotics.output_root(root)
            self.assertEqual(json.loads((output / "rejected_sources.json").read_text()), rejected)
            catalog = json.loads((output / "catalog.json").read_text())
            self.assertEqual(catalog["rejected_source_videos"], 1)
            (part / "rejected_sources.json").write_text("[]")
            with self.assertRaisesRegex(RuntimeError, "rejected source manifest changed"):
                robotics.verify_part(root, plan, plan_hash, 0)
            with self.assertRaisesRegex(RuntimeError, "rejected source manifest changed"):
                robotics.finalize(root, plan_path)

    def test_nonempty_corrupt_member_still_fails_with_source_name(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(directory, [b"nonempty invalid video"])
            with self.assertRaisesRegex(RuntimeError, "observations/source.tar:episode/videos/0.mp4"):
                self.convert(fixture)
            self.assertFalse(robotics.part_path(fixture[0], 0).exists())

    def test_all_empty_part_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(directory, [b"", b""])
            with self.assertRaisesRegex(RuntimeError, "no nonempty video"):
                self.convert(fixture)
            self.assertFalse(robotics.part_path(fixture[0], 0).exists())

    def test_existing_part_without_rejection_fields_remains_verifiable(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.fixture(directory, [self.video_payload()])
            root, raw, plan, plan_path, plan_hash = fixture
            state = self.convert(fixture)
            del state["input_source_videos"]
            del state["rejected_source_videos"]
            state_path = robotics.part_path(root, 0) / "state.json"
            state_path.write_bytes(robotics.media.canonical_json(state))
            self.assertEqual(robotics.verify_part(root, plan, plan_hash, 0), state)
            with self.assertRaisesRegex(RuntimeError, "without deletion receipt"):
                robotics.finalize(root, plan_path)
            streaming.write_receipt(root, plan, plan_hash, 0, state)
            self.assertEqual(robotics.finalize(root, plan_path)["rejected_source_videos"], 0)


if __name__ == "__main__":
    unittest.main()
