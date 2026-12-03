from __future__ import annotations

from fractions import Fraction
import unittest

from scripts import build_k710_video_lance_shard as k710
from scripts import build_pe_video_full_video_lance_shard as pe_video
from scripts import build_ssv2_full_video_lance_shard as ssv2
from scripts import build_bvd_video_lance as bvd


class Fps8ContractTest(unittest.TestCase):
    def test_every_dataset_stores_one_8fps_stream(self) -> None:
        for module in (k710, pe_video, ssv2):
            self.assertEqual(module.SOURCE_SEMANTIC_FPS, 16)
            self.assertEqual(module.SOURCE_TEMPORAL_STRIDE, 2)
            self.assertEqual(module.TARGET_FPS, 8)
            self.assertEqual(module.TEMPORAL_PHASES, 1)
        self.assertEqual(k710.TARGET_FPS / k710.TEMPORAL_PHASES, 8)
        self.assertEqual(pe_video.STORED_FPS, Fraction(8, 1))
        self.assertEqual(ssv2.PHASE_FPS, Fraction(8, 1))

    def test_phase_offsets_and_steps(self) -> None:
        pe = pe_video.codec_parameters()
        ss = ssv2.production_parameters()
        for parameters in (pe, ss):
            self.assertEqual(parameters["source_semantic_fps"], 16)
            self.assertEqual(parameters["source_temporal_stride"], 2)
            self.assertEqual(parameters["training_temporal_stride"], 1)
            stored_fps = parameters.get("stored_fps", parameters.get("target_fps"))
            self.assertEqual(stored_fps, 8.0)
            self.assertEqual(parameters["source_phase_offsets_seconds"], [0.0])

    def test_resize_contract_is_even_with_384_short_edge(self) -> None:
        for module in (k710, pe_video, ssv2, bvd):
            width, height = module.target_shape(853, 480)
            self.assertEqual(min(width, height), 384)
            self.assertEqual(width % 2, 0)
            self.assertEqual(height % 2, 0)

    def test_output_names_identify_the_8fps_corpus(self) -> None:
        self.assertIn("fps8", pe_video.OUTPUT_NAME)
        self.assertIn("8fps", k710.FORMAT)
        self.assertIn("8fps", ssv2.FORMAT)
        self.assertIn("source_logical_frames_8fps", ssv2.RETAINED_FIELDS)
        self.assertNotIn("source_logical_frames_16fps", ssv2.RETAINED_FIELDS)

    def test_physical_video_blob_bounds(self) -> None:
        self.assertEqual(k710.STORED_FRAMES, 64)
        self.assertEqual(pe_video.PHYSICAL_BLOB_FRAMES, 64)
        self.assertEqual(ssv2.PHYSICAL_BLOB_FRAMES, 64)
        self.assertEqual(bvd.TARGET_BLOCK_FRAMES, 64)
        self.assertEqual(bvd.MAX_BLOCK_FRAMES, 96)
        self.assertIn("clip64", pe_video.OUTPUT_NAME)
        self.assertIn("clip64", ssv2.OUTPUT_NAME)
        self.assertIn("flex64max96", bvd.OUTPUT_NAME)
        self.assertIn("ptsnearest", bvd.OUTPUT_NAME)
        parameters = bvd.production_parameters()
        self.assertEqual(parameters["minimum_encoded_phase_frames"], 1)
        self.assertEqual(parameters["maximum_encoded_phase_frames"], 96)
        self.assertEqual(parameters["physical_blob_target_frames"], 64)
        self.assertEqual(parameters["physical_blob_max_frames"], 96)
        self.assertEqual(parameters["source_chunking_policy"], bvd.CHUNKING_POLICY)
        self.assertEqual(
            parameters["source_resampling_policy"], bvd.RESAMPLING_POLICY
        )
        self.assertEqual(parameters["short_chunk_padding"], "none")
        self.assertEqual(parameters["crf"], 23)
        self.assertEqual(parameters["gop"], 8)
        self.assertEqual(parameters["payload_column"], "h264")
        self.assertIn("indexed", bvd.OUTPUT_NAME)


if __name__ == "__main__":
    unittest.main()
