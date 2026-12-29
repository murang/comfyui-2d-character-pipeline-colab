import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from drivers import run_w2_video_gen as w2
from drivers.motion_presets import DEFAULT_NEGATIVE, MOTIONS, motion_prompts


def inputs_for(graph, class_type):
    return next(node["inputs"] for node in graph.values() if node["class_type"] == class_type)


class W2FrameCountTest(unittest.TestCase):
    def test_trim_after_decode_before_encoding(self):
        for requested, generated in ((2, 5), (78, 81), (79, 81), (80, 81), (82, 85), (4096, 4097)):
            for tiled in (False, True):
                with self.subTest(frames=requested, tiled=tiled):
                    graph = w2.build_workflow("run", "reference.png", requested, tiled)
                    self.assertEqual(inputs_for(graph, "WanImageToVideo")["length"], generated)
                    video = inputs_for(graph, "CreateVideo")
                    self.assertEqual(video["fps"], 16)
                    trim_id, slot = video["images"]
                    self.assertEqual((graph[trim_id]["class_type"], slot), ("ImageFromBatch", 0))
                    trim = graph[trim_id]["inputs"]
                    self.assertEqual((trim["batch_index"], trim["length"]), (0, requested))
                    decode_id, slot = trim["image"]
                    decode_type = "VAEDecodeTiled" if tiled else "VAEDecode"
                    self.assertEqual((graph[decode_id]["class_type"], slot), (decode_type, 0))

    def test_aligned_lengths_keep_the_original_video_path(self):
        for frames in (1, 17, 33, 49, 81):
            with self.subTest(frames=frames):
                graph = w2.build_workflow("run", "reference.png", frames)
                self.assertEqual(inputs_for(graph, "WanImageToVideo")["length"], frames)
                decode_id, slot = inputs_for(graph, "CreateVideo")["images"]
                self.assertEqual((graph[decode_id]["class_type"], slot), ("VAEDecode", 0))
                self.assertNotIn("ImageFromBatch", {n["class_type"] for n in graph.values()})

    def test_invalid_output_counts_are_rejected(self):
        for frames in (0, -1, 4097, True, 80.5, "80"):
            with self.subTest(frames=frames), self.assertRaisesRegex(ValueError, "frame count"):
                w2.build_workflow("run", "reference.png", frames)


class W2MotionPresetsTest(unittest.TestCase):
    def test_presets_drive_reference_image_and_both_prompts_for_49_frames(self):
        self.assertTrue({"idle_breathing", "sprint_stop", "jump_land", "dodge_roll", "spin_jump", "wave_bow"} <= MOTIONS.keys())
        positives = set()
        for motion in MOTIONS:
            with self.subTest(motion=motion):
                graph = w2.build_workflow("hero_take", "reference.png", 49, True, motion=motion)
                wan = inputs_for(graph, "WanImageToVideo")
                self.assertEqual(wan["length"], 49)
                load_id, slot = wan["start_image"]
                self.assertEqual((graph[load_id]["class_type"], slot), ("LoadImage", 0))
                self.assertEqual(graph[load_id]["inputs"]["image"], "reference.png")
                positive, negative = motion_prompts(motion)
                positives.add(positive)
                for key, expected in (("positive", positive), ("negative", negative)):
                    text_id, slot = wan[key]
                    self.assertEqual((graph[text_id]["class_type"], slot), ("CLIPTextEncode", 0))
                    self.assertEqual(graph[text_id]["inputs"]["text"], expected)
                self.assertNotEqual(negative, w2.NEG_PROMPT)
                self.assertTrue(inputs_for(graph, "SaveVideo")["filename_prefix"].endswith("/hero_take/hero_take"))
        self.assertEqual(len(positives), len(MOTIONS))
        self.assertIn("roll", motion_prompts("dodge_roll")[0].lower())

    def test_legacy_arguments_keep_original_idle_prompts_even_with_a_preset_named_directory(self):
        graph = w2.build_workflow("spin_jump", "keyframe.png")
        wan = inputs_for(graph, "WanImageToVideo")
        self.assertEqual(wan["length"], 33)
        self.assertEqual(graph[wan["positive"][0]]["inputs"]["text"], w2.POS_PROMPT)
        self.assertEqual(graph[wan["negative"][0]]["inputs"]["text"], w2.NEG_PROMPT)
        self.assertTrue(inputs_for(graph, "SaveVideo")["filename_prefix"].endswith("/spin_jump/spin_jump"))

    def test_custom_prompts_preserve_multiline_text_and_explicit_empty_negative(self):
        positive = "  原地转身。\nKeep the same outfit.  "
        for negative, expected in ((None, DEFAULT_NEGATIVE), ("", ""), ("镜头晃动", "镜头晃动")):
            with self.subTest(negative=negative):
                graph = w2.build_workflow("jump_land", "upload.png", positive_prompt=positive,
                                          negative_prompt=negative)
                wan = inputs_for(graph, "WanImageToVideo")
                self.assertEqual(graph[wan["positive"][0]]["inputs"]["text"], positive)
                self.assertEqual(graph[wan["negative"][0]]["inputs"]["text"], expected)

    def test_ambiguous_or_empty_prompt_requests_are_rejected(self):
        for options in ({"positive_prompt": ""}, {"positive_prompt": " \n "},
                        {"negative_prompt": "blur"}, {"negative_prompt": ""},
                        {"motion": "wave_bow", "positive_prompt": "turn"},
                        {"motion": "wave_bow", "negative_prompt": ""}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                w2.build_workflow("hero", "upload.png", **options)

    def test_cli_submits_custom_prompts_and_staged_reference_together(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "input").mkdir()
            source = root / "reference.png"
            source.write_bytes(b"uploaded reference")
            args = ["w2", "--comfyui-root", folder, "--source-image", str(source),
                    "--animation-name", "turn", "--positive-prompt", "turn left",
                    "--negative-prompt", "blur", "--frames", "80"]
            with patch("sys.argv", args), patch.object(w2.client, "submit_and_wait") as submit, \
                    patch.object(w2.client, "saved_file", return_value=root / "turn.mp4"):
                w2.main()
            graph = submit.call_args.args[0]
            wan = inputs_for(graph, "WanImageToVideo")
            self.assertEqual(wan["length"], 81)
            self.assertEqual(inputs_for(graph, "ImageFromBatch")["length"], 80)
            staged = graph[wan["start_image"][0]]["inputs"]["image"]
            self.assertEqual((root / "input" / staged).read_bytes(), source.read_bytes())
            self.assertEqual(graph[wan["positive"][0]]["inputs"]["text"], "turn left")
            self.assertEqual(graph[wan["negative"][0]]["inputs"]["text"], "blur")


if __name__ == "__main__":
    unittest.main()
