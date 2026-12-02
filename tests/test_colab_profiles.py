import unittest
from unittest.mock import Mock, patch

from colab.gpu_profile import detect_profile
from drivers.run_w2_video_gen import build_workflow as video_graph
from drivers.run_w3_spritesheet import build_workflow as sheet_graph


class ColabProfilesTest(unittest.TestCase):
    def test_assigned_gpu_changes_memory_settings_and_preserves_animation(self):
        cases = [
            ("NVIDIA A100-SXM4-40GB", 40, 38, False),
            ("NVIDIA A100 80GB PCIe", 80, 78, False),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.6, 92, False),
            ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 95.6, 24, True),
            ("NVIDIA L4", 22.5, 21, True),
            ("NVIDIA A100-SXM4-40GB", 40, 23, True),
        ]
        for name, total, free, tiled in cases:
            with self.subTest(name=name, free=free):
                cuda = Mock()
                cuda.is_available.return_value = True
                cuda.current_device.return_value = 0
                cuda.get_device_name.return_value = name
                cuda.mem_get_info.return_value = (int(free * 2**30), int(total * 2**30))
                with patch.dict("sys.modules", torch=Mock(cuda=cuda)):
                    profile = detect_profile()
                self.assertEqual("--lowvram" in profile.server_args, tiled)
                self.assertIn("--disable-dynamic-vram", profile.server_args)
                graph = video_graph("idle", "sample.png", tiled_decode=profile.tiled_decode)
                types = {node["class_type"]: node["inputs"] for node in graph.values()}
                self.assertIn("VAEDecodeTiled" if tiled else "VAEDecode", types)
                self.assertEqual(types["WanImageToVideo"]["length"], 33)
                self.assertEqual(types["CreateVideo"]["fps"], 16)
                self.assertEqual(sum(n["class_type"] == "VRAMUnloadModel" for n in graph.values()), 2)
                sheet = sheet_graph("idle", "idle.mp4", types["WanImageToVideo"]["length"])
                self.assertEqual(sum(n["class_type"] == "ImageStitch" for n in sheet.values()), 32)

    def test_cpu_runtime_stops_at_detection(self):
        cuda = Mock()
        cuda.is_available.return_value = False
        with patch.dict("sys.modules", torch=Mock(cuda=cuda)), self.assertRaisesRegex(RuntimeError, "CUDA GPU"):
            detect_profile()
        cuda.mem_get_info.assert_not_called()


if __name__ == "__main__":
    unittest.main()
