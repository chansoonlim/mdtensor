"""Summarize the two measured jobs, excluding checkout, priming and uploads."""

from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def record(root):
    env = os.environ
    log = (root / "test.log").read_text(errors="replace")
    with gzip.open(root / "profiles/bazel.json.gz") as profile:
        events = json.load(profile)["traceEvents"]

    start, ready, test_start, end = (
        int(env[k]) for k in ("START", "READY", "TEST_START", "END")
    )
    restore_start, restored, repo_ms = (
        int(env[k]) for k in ("RESTORE_START", "RESTORED", "REPO_MS")
    )
    if not (
        start <= ready <= test_start <= end
        and start <= restore_start <= restored <= test_start
        and 0 <= repo_ms <= restored - restore_start
    ):
        raise SystemExit("Invalid image or cache timing measurements")
    # Count only the intersection of the image and cache intervals as overlap.
    overlap = max(0, min(ready, restored) - restore_start)
    elapsed = re.search(r"Elapsed time: ([0-9.]+)s", log)
    hits = re.search(r"(\d+) disk cache hit", log)
    tests = re.search(r"Executed (\d+) out of (\d+) tests: (\d+) tests? pass", log)
    if not elapsed or not tests or len(set(tests.groups())) != 1 or int(tests[1]) == 0:
        raise SystemExit("Expected a complete uncached test run and Bazel timings")

    llvm = sum(
        event.get("dur", 0) for event in events
        if event["name"].startswith(("fetching: repository ", "extracting: repository "))
        and event["name"].endswith("+llvm_toolchain_llvm")
    )
    # A CppCompile event can be a cache hit. Only count compiler subprocesses
    # nested inside a test compilation on the same Bazel worker thread.
    starts = defaultdict(list)
    for event in events:
        if event["name"] == "subprocess.run":
            starts[event["tid"]].append(event["ts"])
    compiles = sum(
        any(e["ts"] <= ts < e["ts"] + e["dur"] for ts in starts[e["tid"]])
        for e in events
        if e.get("cat") == "action processing" and e["name"].startswith("Compiling tests/")
        and e.get("args", {}).get("mnemonic") == "CppCompile"
    )
    image = env["IMAGE"]
    info = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
    labels = info["Config"].get("Labels") or {}
    data = {
        "sha": env["GITHUB_SHA"], "headers": env["HEADERS"], "phase": env["PHASE"],
        "strategy": env["LLVM_SOURCE"], "id": image, "layers": info["RootFS"]["Layers"],
        "image_bytes": info["Size"],
        "full_id": labels.get("io.mdtensor.llvm.full-id"),
        "base_layers": int(labels.get("io.mdtensor.llvm.base-layers", 0)),
        "prepare_s": (test_start - start) / 1000,
        "image_s": (ready - start) / 1000, "repo_s": repo_ms / 1000,
        "restore_s": (restored - restore_start) / 1000, "overlap_s": overlap / 1000,
        "cache_wait_s": (restored - restore_start - overlap) / 1000,
        "container_s": (end - test_start) / 1000, "total_s": (end - start) / 1000,
        "bazel_s": float(elapsed[1]), "llvm_s": llvm / 1e6,
        "cache_hits": env["CACHE_HITS"].split(",").count("true"),
        "disk_hits": int(hits[1]) if hits else 0, "compiles": compiles, "tests": int(tests[1]),
    }
    (root / "profiles/metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data))


def report(root):
    rows = [json.loads(p.read_text()) for p in root.rglob("metrics.json")]
    strategies = {r["strategy"] for r in rows}
    if len(rows) != 2 or strategies not in ({"cache", "image"}, {"image", "slim"}):
        raise SystemExit("Expected one measured result per strategy. Re-run all jobs.")
    slim = "slim" in strategies
    by_strategy = {row["strategy"]: row for row in rows}
    a = by_strategy["image" if slim else "cache"]
    b = by_strategy["slim" if slim else "image"]
    if a["sha"] != os.environ["GITHUB_SHA"] or any(
        a[k] != b[k] for k in ("sha", "headers", "phase", "tests")
    ):
        raise SystemExit("Measurements must use identical source and test settings")
    print(f"## Clang opt · {a['headers']} · {a['phase']} · {a['sha'][:12]}\n")
    if slim:
        print("| Metric | Full LLVM | Slim LLVM |")
    else:
        print("| Metric | Bazel-managed LLVM | Full LLVM |")
    print("|---|---:|---:|")
    if slim or all("image_bytes" in row for row in rows):
        print(f"| Local Docker image (MiB) | {a['image_bytes']/2**20:.1f} | {b['image_bytes']/2**20:.1f} |")
    for k, label in (
        ("prepare_s", "Preparation wall time"),
        ("image_s", "↳ Image preparation and identification"),
        ("restore_s", "↳ Actions cache restore (parallel)"),
        ("repo_s", "↳ Prepared repositories within restore"),
        ("overlap_s", "↳ Cache restore during image preparation"),
        ("cache_wait_s", "↳ Cache restore after image ready"),
        ("container_s", "Test container"),
        ("bazel_s", "↳ Bazel test inside container"),
        ("llvm_s", "↳ LLVM fetch and extraction inside Bazel"),
        ("total_s", "**Total**"),
    ):
        print(f"| {label} | {a[k]:.3f} s | {b[k]:.3f} s |")
    for k, label in (("cache_hits", "Exact cache keys"), ("disk_hits", "Bazel disk hits"),
                     ("compiles", "Observed test compiler invocations"),
                     ("tests", "Executed test targets")):
        print(f"| {label} | {a[k]} | {b[k]} |")
    print("\nTotal is preparation wall time plus test container time. "
          "Overlapping work counts once. Priming and uploads are excluded.\n")
    # Full and slim are siblings. The slim label identifies the exact
    # source image. Only the layers from the common base should match.
    n = b["base_layers"] if slim else len(a["layers"])
    if slim and (
        b["full_id"] != a["id"] or a["llvm_s"]
        or not 0 < b["image_bytes"] < a["image_bytes"]
    ):
        raise SystemExit("Unexpected source, LLVM download or image size. Check Prebuild CI images.")
    if (
        not 0 < n <= min(len(a["layers"]), len(b["layers"]))
        or b["layers"][:n] != a["layers"][:n] or b["llvm_s"]
    ):
        raise SystemExit("Mismatched base layers or unexpected LLVM fetch in the image arm")
    if a["phase"] == "warm":
        if a["disk_hits"] != b["disk_hits"] or any(
            r["cache_hits"] != 3 or r["disk_hits"] == 0 or r["llvm_s"] or r["compiles"]
            for r in rows
        ):
            raise SystemExit("Incomplete warm cache. Check the profiles and re-run all jobs.")
    elif any(r["cache_hits"] or r["disk_hits"] for r in rows):
        raise SystemExit("Cold run unexpectedly reused a cache")
    delta = a["total_s"] - b["total_s"]
    if slim:
        reduction = 100 * (1 - b["image_bytes"] / a["image_bytes"])
        print(f"Local image size decreased by {reduction:.1f}%. "
              f"Image preparation saved {a['image_s'] - b['image_s']:+.3f} s.\n")
    print(f"**Total time saved** {delta:+.3f} s ({100 * delta / a['total_s']:+.1f}%).")


if __name__ == "__main__":
    {"record": record, "report": report}[sys.argv[1]](Path(sys.argv[2]))
