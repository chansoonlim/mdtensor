# SPDX-License-Identifier: Apache-2.0
"""Single-writer progress and deterministic replay for Linux add calibration."""

import fcntl
import hashlib
import json
import math
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def atomic_json(path, data):
    """Publish a complete document to readers monitoring the run."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(args):
    # Avoid live fields such as frequency, current load and the executing CPU.
    root = Path(__file__).resolve().parent
    sources = [p for p in root.glob("*.py") if not p.name.startswith("test_")]
    sources.append(root.parents[1] / "benchmarks" / "compare.py")
    cpu = [line for line in Path("/proc/cpuinfo").read_bytes().splitlines()
           if line.partition(b":")[0].strip() in
           {b"processor", b"model name", b"microcode", b"flags", b"CPU part",
            b"Features", b"core id", b"physical id"}]
    options = {k: v for k, v in vars(args).items()
               if k not in {"output", "executable", "resume", "progress_interval"}}
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("OMP_", "KMP_", "GOMP_", "BENCHMARK_")) or
           k in ("MDTENSOR_BENCHMARK_FLAGS", "LD_PRELOAD", "LD_LIBRARY_PATH")}
    return dict(version=1, executable_sha256=digest(args.executable),
                source_sha256={p.name: digest(p) for p in sources},
                options=json.loads(json.dumps(options, default=str)), environment=env,
                host=platform.node(), kernel=platform.release(), machine=platform.machine(),
                cpu_sha256=hashlib.sha256(b"\n".join(cpu)).hexdigest(),
                python=platform.python_version(), affinity=sorted(os.sched_getaffinity(0)))


def duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    """The raw files and append-only receipt log are the replay source.

    The caller validates fresh and cached reports inside report(). Aggregates
    such as samples.jsonl are derived and can be rebuilt without duplicates.
    """

    def __init__(self, args):
        self.args = args
        self.output = Path(args.output)
        self.runs = self.output / "runs"
        self.journal = self.output / "reports.jsonl"
        self.interval = getattr(args, "progress_interval", 10.0)
        if not math.isfinite(self.interval) or self.interval < 0:
            raise ValueError("progress interval must be finite and nonnegative")
        self.seen = set()
        self.cached = {}
        self.prefix = ""
        self.replayed = 0
        self.finished = False

    def __enter__(self):
        # Lock the directory, including the identity check and final export.
        self.fd = os.open(self.output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"calibration already running in {self.output}") from error
            key = identity(self.args)
            checkpoint = self.output / "checkpoint.json"
            if getattr(self.args, "resume", False):
                if not checkpoint.is_file():
                    raise ValueError("no checkpoint to resume")
                old = json.loads(checkpoint.read_text())
                if key != old:
                    fields = [k for k in key if not isinstance(old, dict) or old.get(k) != key[k]]
                    raise ValueError("checkpoint mismatch: " + ", ".join(fields))
                # An interrupt immediately after writing the identity is safe
                # to resume if no measurements have started yet.
                if not self.journal.exists() and not (self.output / "progress.json").exists():
                    self.runs.mkdir(exist_ok=True)
                    if not any(self.runs.iterdir()):
                        self.journal.touch()
                self._recover()
            else:
                if checkpoint.exists() or self.runs.exists() or self.journal.exists():
                    raise ValueError("use a new output directory or --resume")
                atomic_json(checkpoint, key)
                self.runs.mkdir()
                self.journal.touch()
            self.started = time.monotonic()
            self.stage("initialization")
            return self
        except BaseException:
            os.close(self.fd)
            raise

    def _recover(self):
        if not self.runs.is_dir() or not self.journal.is_file():
            raise ValueError("incomplete checkpoint")
        with self.journal.open("rb+") as stream:
            while True:
                pos = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    # A killed writer may leave one incomplete final receipt.
                    stream.truncate(pos)
                    break
                name, sha, table = json.loads(line)
                if Path(name).name != name or not name.endswith(".json") or name in self.cached:
                    raise ValueError("invalid checkpoint receipt")
                raw = self.runs / name
                if not raw.exists():
                    # Receipt written immediately before atomic publication.
                    temp = raw.with_suffix(".tmp")
                    if not temp.is_file() or digest(temp) != sha or stream.read(1):
                        raise ValueError(f"missing report {name}")
                    temp.replace(raw)
                self.cached[name] = (sha, table)
        if set(self.cached) != {p.name for p in self.runs.glob("*.json")}:
            raise ValueError("untracked raw reports in checkpoint")

    def __exit__(self, kind, error, trace):
        try:
            if not self.finished:
                self._show("interrupted" if kind is KeyboardInterrupt else "incomplete")
        finally:
            os.close(self.fd)

    def stage(self, name, total=None):
        """total counts benchmark processes in this stage, if known."""
        self.name, self.total, self.n = self.prefix + name, total, None
        self.done = self.new = 0
        self.seconds = 0.0
        self._show("running")

    def _show(self, status):
        now = time.monotonic()
        self.last = now
        eta = None
        count = str(self.done)
        if self.total is not None:
            count += f"/{self.total}"
            if self.total:
                count += f" ({100 * self.done / self.total:.1f}%)"
            if self.new:
                eta = max(0, self.total - self.done) * self.seconds / self.new
        elapsed = now - self.started
        row = dict(status=status, stage=self.name, n=self.n, stage_done=self.done,
                   stage_total=self.total, reports=len(self.seen), replayed=self.replayed,
                   elapsed_s=round(elapsed, 2), stage_eta_s=None if eta is None else round(eta, 2))
        atomic_json(self.output / "progress.json", row)
        if self.interval:
            suffix = "" if eta is None else f" stage ETA {duration(math.ceil(eta))}"
            print(f"[{status}] {self.name} {count} n={self.n or '-'} "
                  f"reports={len(self.seen)} replayed={self.replayed} "
                  f"elapsed {duration(elapsed)}{suffix}", file=sys.stderr, flush=True)

    def heartbeat(self):
        if time.monotonic() - self.last >= (self.interval or 10):
            self._show("running")

    @contextmanager
    def report(self, raw, n, profile=None):
        """Yield a writable temporary path or a verified cached report."""
        if raw.parent != self.runs or raw.suffix != ".json" or raw.name in self.seen:
            raise ValueError(f"invalid or duplicate report {raw}")
        self.n = n
        if not self.done:
            self._show("running")
        self.heartbeat()
        table = digest(profile) if profile is not None else None
        cached = raw.name in self.cached
        if cached:
            if (digest(raw), table) != self.cached[raw.name]:
                raise ValueError(f"report or profile mismatch: {raw.name}")
            yield raw, True
            self.replayed += 1
        else:
            if raw.exists() or self.replayed != len(self.cached):
                raise ValueError(f"unexpected report before replay completed: {raw.name}")
            temp = raw.with_suffix(".tmp")
            temp.unlink(missing_ok=True)
            start = time.monotonic()
            yield temp, False
            row = [raw.name, digest(temp), table]
            with self.journal.open("a") as log:
                log.write(json.dumps(row) + "\n")
            temp.replace(raw)
            self.new += 1
            self.seconds += time.monotonic() - start
        self.seen.add(raw.name)
        self.done += 1
        if self.done == self.total:
            self._show("running")
        else:
            self.heartbeat()

    def check_replay(self):
        if self.replayed != len(self.cached):
            raise ValueError("not all cached reports were replayed")

    def finish(self):
        self.check_replay()
        self._show("complete")
        self.finished = True
