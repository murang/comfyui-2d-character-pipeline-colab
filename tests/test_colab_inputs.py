import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from colab.inputs import prepare_inputs
from drivers.motion_presets import DEFAULT_NEGATIVE, motion_prompts

try:
    from PIL import Image
except ModuleNotFoundError:
    Image = None


def encode_image(image, fmt="PNG", **options):
    data = BytesIO()
    image.save(data, fmt, **options)
    return data.getvalue()


def manifest(*actions):
    return json.dumps({"actions": actions}, ensure_ascii=False).encode("utf-8")


@unittest.skipUnless(Image, "Image preparation requires Pillow")
class ColabInputsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "run"
        image = Image.new("RGBA", (200, 100), "red")
        image.paste((0, 0, 0, 0), (0, 0, 100, 100))
        self.ref = {"角色.PNG": encode_image(image)}

    def test_colab_completes_split_uploads_once_and_reuses_both_files(self):
        text = {"jump.txt": b"Jump."}
        config = {"actions.json": manifest({"name": "jump", "prompt": "Jump."})}
        for index, (first, extra) in enumerate(((text, self.ref), (self.ref, config))):
            colab = Mock()
            colab.files.upload.return_value = extra
            with self.subTest(first=list(first)), patch.dict("sys.modules", {"google.colab": colab}):
                uploads = first.copy()
                actions = prepare_inputs(uploads, self.run_dir / f"first-{index}")
                self.assertEqual([(a.name, a.prompt) for a in actions], [("jump", "Jump.")])
                self.assertEqual(uploads, {**first, **extra})
                colab.files.upload.assert_called_once()
                colab.files.upload.reset_mock()
                self.assertEqual(prepare_inputs(uploads, self.run_dir / f"retry-{index}"), actions)
                colab.files.upload.assert_not_called()

    def test_text_files_preserve_multiline_prompts_and_prepare_white_padded_rgb(self):
        prompt = "举起右手。\n保持镜头不动。"
        actions = prepare_inputs({**self.ref, "挥手.txt": prompt.encode("utf-8-sig"),
                                  "jump.txt": b"Jump."}, self.run_dir)
        self.assertEqual({a.name: a.prompt for a in actions}, {"挥手": prompt, "jump": "Jump."})
        self.assertTrue(all(a.negative_prompt == DEFAULT_NEGATIVE for a in actions))
        with Image.open(self.run_dir / "reference.png") as frame:
            self.assertEqual((frame.mode, frame.size), ("RGB", (512, 512)))
            self.assertEqual(frame.getpixel((400, 64)), (255, 255, 255))  # padding
            self.assertEqual(frame.getpixel((64, 256)), (255, 255, 255))  # transparent
            self.assertEqual(frame.getpixel((400, 256)), (255, 0, 0))

    def test_jpeg_orientation_is_applied_before_resizing(self):
        image = Image.new("RGB", (100, 200), "black")
        exif = image.getexif()
        exif[274] = 6  # Rotate the portrait image 90 degrees clockwise.
        prepare_inputs({"hero.jpg": encode_image(image, "JPEG", exif=exif),
                        "idle.txt": b"Stand still."}, self.run_dir)
        with Image.open(self.run_dir / "reference.png") as frame:
            self.assertEqual(frame.getpixel((64, 256)), (0, 0, 0))
            self.assertEqual(frame.getpixel((256, 64)), (255, 255, 255))

    def test_json_resolves_prompts_in_order_and_saved_inputs_can_be_uploaded_again(self):
        data = manifest({"name": "转身", "prompt": "转一圈", "negative_prompt": "镜头晃动"},
                        {"name": "pause", "prompt": "Pause.", "negative_prompt": ""},
                        {"motion": "jump_land"})
        actions = prepare_inputs({**self.ref, "motions.json": data}, self.run_dir)
        self.assertEqual([(a.name, a.prompt, a.negative_prompt) for a in actions], [
            ("转身", "转一圈", "镜头晃动"), ("pause", "Pause.", ""),
            ("jump_land", *motion_prompts("jump_land")),
        ])
        saved = {name: (self.run_dir / name).read_bytes() for name in ("reference.png", "prompts.json")}
        repeated = prepare_inputs(saved, self.run_dir.with_name("second"))
        self.assertEqual(repeated, actions)

    def test_broken_image_is_rejected_before_creating_the_output_directory(self):
        with self.assertRaises(ValueError):
            prepare_inputs({"broken.png": b"no image", "idle.txt": b"Stand still."}, self.run_dir)
        self.assertFalse(self.run_dir.exists())


class UploadValidationTest(unittest.TestCase):
    def test_colab_cancel_or_invalid_supplement_preserves_first_upload(self):
        first = {"jump.txt": b"Jump."}
        colab = Mock()
        with TemporaryDirectory() as folder, patch.dict("sys.modules", {"google.colab": colab}):
            run_dir = Path(folder) / "run"
            for extra in ({}, {"other.txt": b"Run."}, {"a.png": b"a", "b.jpg": b"b"}):
                with self.subTest(extra=list(extra)):
                    uploads = first.copy()
                    colab.files.upload.side_effect = [extra]
                    with self.assertRaises(ValueError):
                        prepare_inputs(uploads, run_dir)
                    self.assertEqual(uploads, first)
                    self.assertFalse(run_dir.exists())
                    colab.files.upload.assert_called_once()
                    colab.files.upload.reset_mock()

    def test_invalid_uploads_fail_before_decoding_images_or_creating_output(self):
        ref = {"hero.png": b""}
        text = {"move.txt": b"Run."}
        action = {"name": "run", "prompt": "Run."}
        cases = [
            {}, text, ref, {**ref, **text, "another.jpg": b""}, {**ref, "source.zip": b""},
            {**ref, "empty.txt": b" \n"}, {**ref, "bad.txt": b"\xff"},
            {**ref, **text, "a.json": manifest(action)},
            {**ref, "my move.txt": b"Run.", "my_move.txt": b"Jump."},
        ]
        for data in (b"{", manifest(), manifest(action, action), manifest({"motion": "unknown"}),
                     manifest({**action, "motion": "wave_bow"}),
                     manifest({"name": "../outside", "prompt": "Run."}),
                     manifest({"name": "test", "prompt": " "}),
                     manifest({**action, "negative_prompt": 1})):
            cases.append({**ref, "actions.json": data})
        with TemporaryDirectory() as folder, patch("colab.inputs._first_frame", side_effect=AssertionError):
            run_dir = Path(folder) / "run"
            for uploads in cases:
                with self.subTest(uploads=uploads):
                    with self.assertRaises(ValueError):
                        prepare_inputs(uploads, run_dir)
                    self.assertFalse(run_dir.exists())


if __name__ == "__main__":
    unittest.main()
