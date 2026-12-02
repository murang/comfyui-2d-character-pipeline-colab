import subprocess
import unittest
from unittest.mock import Mock, patch

from tools import watch_colab_gpu as watcher
from tools.watch_colab_gpu import AcceleratorRejected, CapacityUnavailable, Session, watch


class WatchColabGpuTest(unittest.TestCase):
    def setUp(self):
        logger = patch("tools.watch_colab_gpu.log")
        logger.start()
        self.addCleanup(logger.stop)
        self.active = []
        self.observed = []
        self.sessions = Mock(side_effect=self.list_sessions)
        self.notify = Mock()
        self.seconds = 0
        self.attempts = []

    def list_sessions(self):
        self.observed = list(self.active)
        return self.observed

    def wait(self, seconds):
        self.assertEqual(seconds, 30)
        self.seconds += seconds
        self.assertLessEqual(self.seconds, 300, "The watcher kept polling after the expected outcome")

    def run_watch(self, outcomes, **options):
        responses = iter(outcomes)

        def allocate(gpu, session, high_mem):
            self.attempts.append((self.seconds, gpu, session, high_mem))
            response = next(responses)
            if isinstance(response, Exception):
                raise response
            # A successful allocation becomes visible through list_sessions.
            self.active.append(Session(session, response))

        watch(self.sessions, allocate, self.wait, self.notify, **options)

    def test_rotates_every_30_seconds_and_stops_after_verified_success(self):
        self.run_watch([CapacityUnavailable(), CapacityUnavailable(), CapacityUnavailable(), "L4"],
                       session="hero", high_mem=True)
        self.assertEqual(self.attempts, [
            (0, "L4", "hero", True),
            (30, "A100", "hero", True),
            (60, "G4", "hero", True),
            (90, "L4", "hero", True),
        ])
        self.assertIn(Session("hero", "L4"), self.observed)
        self.notify.assert_called_once_with("hero", "L4")

    def test_existing_named_session_notifies_without_another_allocation(self):
        self.active.append(Session("character-gpu", "G4"))
        self.run_watch([])
        self.assertEqual(self.attempts, [])
        self.assertEqual(self.seconds, 0)
        self.notify.assert_called_once_with("character-gpu", "G4")

    def test_success_without_a_confirmed_session_stops_without_retrying_allocation(self):
        allocate = Mock()
        sessions = Mock(side_effect=[[] for _ in range(10)])
        with self.assertRaises(RuntimeError):
            watch(sessions, allocate, Mock(), self.notify)
        allocate.assert_called_once_with("L4", "character-gpu", False)
        self.notify.assert_not_called()

    def test_a_gpu_already_in_use_is_skipped(self):
        self.active.append(Session("working", "L4"))
        self.run_watch(["A100"])
        self.assertEqual(self.attempts, [(0, "A100", "character-gpu", False)])
        self.notify.assert_called_once_with("character-gpu", "A100")

    def test_all_types_occupied_waits_until_one_becomes_available(self):
        occupied = [Session("other-" + gpu, gpu) for gpu in ("L4", "A100", "G4")]
        self.sessions.side_effect = lambda: occupied if self.seconds == 0 else self.active + occupied[:2]
        self.run_watch(["G4"])
        self.assertEqual(self.attempts, [(30, "G4", "character-gpu", False)])
        self.notify.assert_called_once_with("character-gpu", "G4")

    def test_rejected_type_stays_disabled_after_the_order_wraps(self):
        self.run_watch([AcceleratorRejected(), CapacityUnavailable(), CapacityUnavailable(), "A100"])
        self.assertEqual([a[:2] for a in self.attempts], [(0, "L4"), (30, "A100"), (60, "G4"), (90, "A100")])
        self.notify.assert_called_once_with("character-gpu", "A100")

    def test_all_types_rejected_stops(self):
        with self.assertRaises(RuntimeError):
            self.run_watch([AcceleratorRejected(), AcceleratorRejected(), AcceleratorRejected()])
        self.assertEqual([a[1] for a in self.attempts], ["L4", "A100", "G4"])
        self.notify.assert_not_called()

    def test_unknown_allocation_error_does_not_send_a_second_request(self):
        with self.assertRaises(RuntimeError):
            self.run_watch([RuntimeError("Lost response while allocating")])
        self.assertEqual(self.attempts, [(0, "L4", "character-gpu", False)])
        self.notify.assert_not_called()

    def test_lost_session_list_fails_before_requesting_any_gpu(self):
        self.sessions.side_effect = RuntimeError("Cannot list sessions")
        with self.assertRaises(RuntimeError):
            self.run_watch([])
        self.assertEqual(self.attempts, [])
        self.notify.assert_not_called()


class ColabCliTest(unittest.TestCase):
    @patch.object(watcher.subprocess, "run")
    def test_uses_backend_inventory_and_disables_cli_assignment_retries(self, run):
        listing = ("[colab] Pruned 1 stale local session(s).\n"
                   "[?] ep1 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
                   "[character-gpu] ep2 | Hardware: G4 | Shape: High-RAM | Variant: GPU\n")
        run.return_value = subprocess.CompletedProcess([], 0, listing, "")
        self.assertEqual(watcher.list_sessions(), [Session("?", "L4"), Session("character-gpu", "G4")])
        run.return_value = subprocess.CompletedProcess([], 0, "[colab] Session READY.\n", "")
        watcher.allocate("A100", "character-gpu", high_mem=True)
        self.assertEqual(run.call_args.args[0], ["colab", "new", "-s", "character-gpu", "--gpu", "A100", "--high-mem"])
        self.assertEqual(run.call_args.kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"], "0")

    @patch.object(watcher, "cli")
    def test_unknown_listing_and_auth_failure_do_not_count_as_no_sessions(self, cli):
        for out, err in [("unknown format", ""), ("[colab] No active sessions found on server.", "Authentication failed")]:
            with self.subTest(out=out):
                cli.return_value = subprocess.CompletedProcess([], 0, out, err)
                with self.assertRaises(RuntimeError):
                    watcher.list_sessions()

    @patch.object(watcher, "cli")
    def test_distinguishes_backend_refusals_from_unknown_post_results(self, cli):
        for message, error in [
            ("[colab] Allocation refused (precondition failed).", CapacityUnavailable),
            ("[colab] Backend rejected accelerator 'G4'.", AcceleratorRejected),
            ("429 Too Many Requests", RuntimeError),
            ("ReadTimeout", RuntimeError),
        ]:
            with self.subTest(message=message):
                cli.return_value = subprocess.CompletedProcess([], 1, "", message)
                with self.assertRaises(error) as raised:
                    watcher.allocate("G4", "character-gpu", False)
                self.assertIs(type(raised.exception), error)


if __name__ == "__main__":
    unittest.main()
