import importlib.util
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from colab import setup_pipeline as setup


class TokenizerSetupTest(unittest.TestCase):
    def test_setup_pins_both_packages_in_server_env_and_surfaces_import_errors(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            python = root / ".colab-runtime" / "venv" / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.touch()
            failure = "VersionError: incompatible versions loading sentencepiece_model.proto"
            with patch.object(setup, "_checkout"), patch.object(setup, "_link_node"), \
                    patch.object(setup.metadata, "version", return_value="1.0"), \
                    patch.object(setup.subprocess, "run") as run:
                run.side_effect = [subprocess.CompletedProcess([], 0),
                                   subprocess.CompletedProcess([], 1, stderr=f"Traceback ...\n{failure}\n")]
                with self.assertRaisesRegex(RuntimeError, "sentencepiece_model.proto"):
                    setup.install_pipeline(root)
            install, check = (call.args[0] for call in run.call_args_list)
            self.assertEqual(install[:4], [python, "-m", "pip", "install"])
            self.assertIn("sentencepiece==0.2.1", install)
            self.assertIn("protobuf==6.33.6", install)
            self.assertEqual(check[:2], [python, "-c"])

    def test_missing_tokenizer_stops_before_loading_gpu_packages(self):
        with patch.object(setup, "_check_gguf_tokenizer", side_effect=ImportError("ModelProto")):
            with self.assertRaisesRegex(ImportError, "ModelProto"):
                setup._check_inference_packages()

    @unittest.skipUnless(importlib.util.find_spec("sentencepiece"), "Requires SentencePiece")
    def test_real_model_proto_round_trip(self):
        setup._check_gguf_tokenizer()
