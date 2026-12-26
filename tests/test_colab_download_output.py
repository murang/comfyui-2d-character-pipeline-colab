import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO

from colab.setup_pipeline import run_model_download


class DownloadOutputTest(unittest.TestCase):
    def setUp(self):
        self.output = StringIO()

    def run_script(self, script, stage="--w2"):
        with redirect_stdout(self.output):
            run_model_download([sys.executable, "-c", script, stage, "--token", "cli-secret"])

    def test_progress_from_real_subprocess_without_hub_warnings(self):
        self.run_script("""
import sys
print("Preparing 4 model files for W2")
print("  [download] repo/file.gguf")
print("Hub warning: https://invalid.example/?token=secret", file=sys.stderr)
print("  [ready] file.gguf")
print("Models ready in /content/ComfyUI/models")
""")
        self.assertEqual(self.output.getvalue().splitlines(), [
            "Preparing 4 model files for W2", "  [download] repo/file.gguf",
            "  [ready] file.gguf", "Models ready in /content/ComfyUI/models",
        ])

    def test_failure_surfaces_final_safe_error_only(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_script("""
import sys
print("  [retry] 2/3")
print("HTTPError: forbidden", file=sys.stderr)
print("  https://invalid.example/?signature=secret", file=sys.stderr)
print("[error] Authorization: Bearer secret", file=sys.stderr)
sys.exit("[error] Download failed for repo/file.gguf (HTTP 403).")
""")
        self.assertEqual(str(caught.exception), "[error] Download failed for repo/file.gguf (HTTP 403).")
        self.assertEqual(self.output.getvalue(), "  [retry] 2/3\n")

    def test_fallback_includes_stage_and_code_without_secrets(self):
        with self.assertRaisesRegex(RuntimeError, "W3.*7") as caught:
            self.run_script("""
import sys
print("  [retry] https://invalid.example/?secret")
print("[error] hf_secret", file=sys.stderr)
sys.exit(7)
""", "--w3")
        self.assertNotIn("secret", str(caught.exception))
        self.assertEqual(self.output.getvalue(), "")
