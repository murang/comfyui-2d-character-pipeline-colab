import unittest

from drivers import run_w2_video_gen as w2
from drivers.motion_presets import MOTIONS, motion_prompts


def inputs_for(graph, class_type):
    return next(node["inputs"] for node in graph.values() if node["class_type"] == class_type)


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


if __name__ == "__main__":
    unittest.main()
