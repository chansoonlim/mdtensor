# SPDX-License-Identifier: Apache-2.0
"""Check replay and interruption boundaries without running benchmarks."""

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import progress


class Checkpoint(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.exe = self.root / "add"
        self.exe.write_bytes(b"binary")
        self.args = argparse.Namespace(output=self.root, executable=self.exe,
                                       sizes=(7, 31), progress_interval=0)
        self.raw = self.root / "runs" / "7-1-auto-plain.json"
        self.status = self.root / "progress.json"

    def record(self, profile=None):
        with progress.Progress(self.args) as log:
            with log.report(self.raw, 7, profile) as (path, cached):
                self.assertFalse(cached)
                path.write_text('{"value": 1}')
                self.assertFalse(self.raw.exists())
            log.finish()
        self.args.resume = True

    def test_resume_replays_complete_reports_and_discards_partial_writes(self):
        second = self.raw.with_name("31-1-auto-plain.json")
        with self.assertRaises(KeyboardInterrupt), progress.Progress(self.args) as log:
            log.stage("discovery", 2)
            with log.report(self.raw, 7) as (path, _):
                path.write_text("{}")
            with log.report(second, 31) as (path, _):
                path.write_text('{"partial":')
                raise KeyboardInterrupt
        self.assertFalse(second.exists())
        self.assertEqual(json.loads(self.status.read_text())["status"], "interrupted")
        self.args.resume = True
        with progress.Progress(self.args) as log:
            log.stage("discovery", 2)
            with log.report(self.raw, 7) as (path, cached):
                self.assertTrue(cached)
                self.assertEqual(path.read_text(), "{}")
            with self.assertRaises(ValueError), log.report(self.raw, 7):
                self.fail("duplicate not rejected")
            with log.report(second, 31) as (path, cached):
                self.assertFalse(cached)
                self.assertFalse(path.exists())
                path.write_text("{}")
            log.finish()
        state = json.loads(self.status.read_text())
        self.assertEqual((state["status"], state["reports"], state["replayed"]),
                         ("complete", 2, 1))

    def test_completed_run_replays_and_recovers_a_pending_rename(self):
        self.record()
        self.raw.rename(self.raw.with_suffix(".tmp"))
        with progress.Progress(self.args) as log:
            with log.report(self.raw, 7) as (path, cached):
                self.assertTrue(cached)
                self.assertEqual(path, self.raw)
            log.finish()
        with (self.root / "reports.jsonl").open("ab") as f:
            f.write(b'["incomplete')
        with progress.Progress(self.args) as log:
            with log.report(self.raw, 7) as (_, cached):
                self.assertTrue(cached)
            log.finish()
        self.assertEqual(len((self.root / "reports.jsonl").read_text().splitlines()), 1)

    def test_changed_inputs_refused(self):
        self.record()
        for change in (patch.dict("os.environ", OMP_THREAD_LIMIT="593"),
                       patch.dict("os.environ", MDTENSOR_BENCHMARK_FLAGS="changed"),
                       patch.object(self.args, "sizes", (7,)),
                       patch("os.sched_getaffinity", return_value={999999})):
            with change, self.assertRaisesRegex(ValueError, "checkpoint mismatch"), \
                    progress.Progress(self.args):
                self.fail("incompatible run started")
        self.exe.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "executable_sha256"), progress.Progress(self.args):
            self.fail("modified binary accepted")
        self.assertTrue(self.raw.exists())

    def test_reject_untrusted_replay(self):
        profile = self.root / "trial.bin"
        profile.write_bytes(b"table")
        self.record(profile)
        profile.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "mismatch"), progress.Progress(self.args) as log, \
                log.report(self.raw, 7, profile):
            self.fail("modified profile accepted")
        profile.write_bytes(b"table")
        self.raw.write_text('{"value": 2}')
        with self.assertRaisesRegex(ValueError, "mismatch"), progress.Progress(self.args) as log, \
                log.report(self.raw, 7, profile):
            self.fail("modified report accepted")
        self.raw.with_name("unknown.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "untracked"), progress.Progress(self.args):
            self.fail("untracked report accepted")

    def test_exclusive_writer_and_progress(self):
        self.args.progress_interval = 5
        output = io.StringIO()
        with redirect_stderr(output), patch("time.monotonic", return_value=0) as clock, \
                progress.Progress(self.args) as log:
            with self.assertRaisesRegex(ValueError, "already running"), progress.Progress(self.args):
                self.fail("second writer started")
            log.stage("holdout", 4)
            with log.report(self.raw, 7) as (path, _):
                path.write_text("{}")
                clock.return_value = 6
            state = json.loads(self.status.read_text())
            self.assertEqual((state["stage_done"], state["stage_eta_s"]), (1, 18))
            log.stage("adaptive")
            self.assertIsNone(json.loads(self.status.read_text())["stage_eta_s"])
            log.finish()
        self.assertIn("n=7", output.getvalue())
        self.assertIn("stage ETA 00:00:18", output.getvalue())


if __name__ == "__main__":
    unittest.main()
