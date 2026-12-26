import hashlib
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from drivers import download_models as downloader


class ModelCacheTest(unittest.TestCase):
    def setUp(self):
        context = ExitStack()
        self.addCleanup(context.close)
        work = Path(context.enter_context(tempfile.TemporaryDirectory()))
        self.cache = work / "Drive" / "models"
        self.first = work / "runtime-1" / "ComfyUI"
        self.second = work / "runtime-2" / "ComfyUI"
        for root in (self.first, self.second):
            (root / "models").mkdir(parents=True)

        self.payloads = {}
        self.high = self.model("W2", "high_noise/high.gguf", "unet", b"high expert", "high.gguf")
        self.vae = self.model("W2", "vae.safetensors", "vae", b"video decoder")
        self.biref = self.model("W3", "birefnet.py", "RMBG/BiRefNet", b"from .BiRefNet_config import C")
        self.weights = self.model("W3", "toon.safetensors", "RMBG/BiRefNet", b"segmentation")
        context.enter_context(patch.object(downloader, "MODEL_LIST", [self.high, self.vae, self.biref, self.weights]))

        hub = ModuleType("huggingface_hub")
        hub.hf_hub_download = self.network = Mock(side_effect=self.serve)
        utils = ModuleType("huggingface_hub.utils")
        utils.WeakFileLock = lambda *args, **kwargs: nullcontext()
        hub.utils = utils
        context.enter_context(patch.dict(sys.modules, {hub.__name__: hub, utils.__name__: utils}))
        context.enter_context(patch.dict(os.environ))
        context.enter_context(redirect_stdout(StringIO()))
        context.enter_context(patch("time.sleep"))

    def model(self, workflow, source, folder, data, name=None):
        self.payloads[source] = data
        return downloader.Model(workflow, "fixture/" + workflow, source, folder, "tiny", name,
                                len(data), hashlib.sha256(data).hexdigest())

    def serve(self, *, filename, local_dir, **kwargs):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.payloads[filename])
        return str(target)

    def cli(self, root, *stages):
        args = ["download_models.py", "--comfyui-root", str(root), "--cache-root", str(self.cache),
                "--token", "fixture-token", *stages]
        with patch.object(sys, "argv", args):
            downloader.main()

    def assert_copies(self, root, *models):
        for model in models:
            for location in (root / "models", self.cache):
                with self.subTest(file=model.source, destination=location):
                    self.assertEqual(model.destination(location).read_bytes(), self.payloads[model.source])

    def test_fresh_runtime_restores_w2_and_w3_from_drive_offline(self):
        self.cli(self.first, "--w2", "--w3")
        models = (self.high, self.vae, self.biref, self.weights)
        self.assertCountEqual([call.kwargs["filename"] for call in self.network.call_args_list],
                              [model.source for model in models])
        self.assert_copies(self.first, *models)

        # RMBG edits the local model source at import time. Drive must keep the original.
        local_code = self.biref.destination(self.first / "models")
        local_code.write_bytes(local_code.read_bytes().replace(b".BiRefNet_", b"BiRefNet_"))
        self.network.reset_mock()
        self.network.side_effect = AssertionError("The fresh runtime must work offline")
        self.cli(self.second, "--w2", "--w3")
        self.network.assert_not_called()
        self.assert_copies(self.second, *models)

    def test_resuming_sprite_export_only_prepares_w3(self):
        self.cli(self.first, "--w3")
        self.assert_copies(self.first, self.biref, self.weights)
        for model in (self.high, self.vae):
            for location in (self.first / "models", self.cache):
                self.assertFalse(model.destination(location).exists())
        self.network.reset_mock()
        self.cli(self.first, "--w2")
        self.assertCountEqual([call.kwargs["filename"] for call in self.network.call_args_list],
                              [self.high.source, self.vae.source])

    def test_same_size_corruption_repairs_from_the_other_copy_or_download(self):
        self.cli(self.first, "--w2")
        model = self.high
        local = model.destination(self.first / "models")
        drive = model.destination(self.cache)
        corrupt = b"?" * len(self.payloads[model.source])
        self.network.reset_mock()
        for damaged in (local, drive):
            damaged.write_bytes(corrupt)
            self.cli(self.first, "--w2")
            self.network.assert_not_called()
            self.assert_copies(self.first, model)

        local.write_bytes(corrupt)
        drive.write_bytes(corrupt)
        self.cli(self.first, "--w2")
        self.network.assert_called_once()
        self.assertEqual(self.network.call_args.kwargs["filename"], model.source)
        self.assert_copies(self.first, self.high, self.vae)

    def test_retry_after_interruption_reuses_completed_files(self):
        def interrupted(*, filename, local_dir, **kwargs):
            if filename == self.vae.source:
                raise OSError("disconnected")
            return self.serve(filename=filename, local_dir=local_dir)

        self.network.side_effect = interrupted
        with self.assertRaises(SystemExit):
            self.cli(self.first, "--w2")
        self.assert_copies(self.first, self.high)
        for location in (self.first / "models", self.cache):
            self.assertFalse(self.vae.destination(location).exists())

        self.network.reset_mock()
        self.network.side_effect = self.serve
        self.cli(self.first, "--w2")
        self.network.assert_called_once()
        self.assertEqual(self.network.call_args.kwargs["filename"], self.vae.source)
        self.assert_copies(self.first, self.high, self.vae)

    def test_timeout_retries_only_the_interrupted_file_without_forcing_a_restart(self):
        def timeout_once(**kwargs):
            if kwargs["filename"] == self.vae.source and self.network.call_count == 2:
                self.assert_copies(self.first, self.high)
                raise TimeoutError("read timed out")
            return self.serve(**kwargs)

        self.network.side_effect = timeout_once
        self.cli(self.first, "--w2")
        self.assertEqual([(call.kwargs["filename"], call.kwargs["force_download"])
                          for call in self.network.call_args_list],
                         [(self.high.source, False), (self.vae.source, False), (self.vae.source, False)])
        self.assert_copies(self.first, self.high, self.vae)

    def test_wrapped_forbidden_error_keeps_status_without_retry_or_credentials(self):
        cause = OSError("https://example.test/file?signature=secret-value")
        cause.response = Mock(status_code=403)
        wrapped = RuntimeError("Authorization: Bearer fixture-token")
        wrapped.__cause__ = cause
        self.network.side_effect = wrapped
        with self.assertRaisesRegex(RuntimeError, "HTTP 403") as caught:
            downloader.download_one(self.high, self.first / "models", "fixture-token")
        self.network.assert_called_once()
        self.assertNotIn("fixture-token", str(caught.exception))
        self.assertNotIn("secret-value", str(caught.exception))

    def serve_corrupt(self, **kwargs):
        path = Path(self.serve(**kwargs))
        path.write_bytes(b"?" * path.stat().st_size)
        return str(path)

    def test_corrupt_payload_forces_one_clean_retry(self):
        def corrupt_once(**kwargs):
            if self.network.call_count == 1:
                return self.serve_corrupt(**kwargs)
            return self.serve(**kwargs)

        self.network.side_effect = corrupt_once
        target = downloader.download_one(self.high, self.first / "models", None)
        self.assertEqual([call.kwargs["force_download"] for call in self.network.call_args_list],
                         [False, True])
        self.assertEqual(target.read_bytes(), self.payloads[self.high.source])

    def test_bad_hub_payload_is_never_published_and_can_be_retried(self):
        self.network.side_effect = self.serve_corrupt
        with self.assertRaises(SystemExit):
            self.cli(self.first, "--w2")
        self.assertEqual([call.kwargs["force_download"] for call in self.network.call_args_list],
                         [False, True])
        for location in (self.first / "models", self.cache):
            self.assertFalse(self.high.destination(location).exists())

        self.network.side_effect = self.serve
        self.cli(self.first, "--w2")
        self.assert_copies(self.first, self.high, self.vae)


if __name__ == "__main__":
    unittest.main()
