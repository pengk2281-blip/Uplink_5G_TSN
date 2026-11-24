"""Restore the local reference into a new directory; optionally recheck saved results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


PACKAGE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_file(path, expected):
    if path.stat().st_size != expected["bytes"]:
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def audit_saved_runs():
    """Called by an isolated Python interpreter in the restored checkout."""
    restored = Path.cwd()
    sys.path.insert(0, str(restored))
    original = (PACKAGE / "../../..").resolve()
    if (original / ".git").is_dir() and (original / "THESIS_GOALS.md").is_file():
        def reject_original_reads(event, args):
            if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(args[0])).absolute()
                if path.is_relative_to(original) and not path.is_relative_to(restored):
                    raise RuntimeError(f"Dependency outside restored checkout: {path}")
        sys.addaudithook(reject_original_reads)

    from tools import replay_vibration_pending_feedback as replay
    from tools import audit_vibration_pending_feedback as audit
    import numpy as np

    seeds = replay.cost.SEEDS
    branches = ("continuous", "send", "wait", "old_narrow", "old_wide")
    for seed in seeds:
        manifests = [replay.baseline.WINDOW_ROOT / str(seed) / "manifest.json"]
        manifests.extend(replay.ROOT / str(seed) / arm / "manifest.json" for arm in branches)
        if any(not path.is_file() for path in manifests):
            raise FileNotFoundError(f"Incomplete saved arms for {seed}")

    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    start_process = subprocess.Popen
    compiler_calls = 0

    def compile_only(command, *args, **kwargs):
        nonlocal compiler_calls
        if not isinstance(command, (list, tuple)) or Path(command[0]).resolve() != compiler.resolve():
            raise RuntimeError(f"Only the C# compiler may run during verification: {command[0]}")
        compiler_calls += 1
        return start_process(command, *args, **kwargs)

    subprocess.Popen = compile_only
    try:
        replay.main()
        audit.main()
    finally:
        subprocess.Popen = start_process
    result = read_json(replay.ROOT / "summary.json")
    print(json.dumps({"seeds": list(seeds), "archives_checked": len(seeds) * (1 + len(branches)),
                      "messages_per_arm": result["messages_per_arm"], "compiler_calls": compiler_calls,
                      "python": sys.version.split()[0], "numpy": np.__version__}))


def restore(target, verify_results):
    target = target.resolve()
    version = read_json(PACKAGE / "version.json")
    if target.exists():
        raise FileExistsError(f"Choose a new directory: {target}")
    for name, expected in version["archive_files"].items():
        check_file(PACKAGE / name, expected)
    subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", "-b", version["branch"],
                    str(PACKAGE / "source.bundle"), str(target)], check=True)
    head = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    if head != version["commit"]:
        raise ValueError("Unexpected source revision")

    files = read_json(target / "BASELINE_FILES.json")
    records = {name for name, info in files.items() if info["in"] == "zip"}
    with zipfile.ZipFile(PACKAGE / "records.zip") as archive:
        names = archive.namelist()
        if set(names) != records or len(names) != len(records):
            raise ValueError("Archive member list differs from the committed manifest")
        for name in names:
            path = (target / name).resolve()
            if not path.is_relative_to(target) or path.is_relative_to(target / ".git") or path.exists():
                raise ValueError(f"Unexpected extraction target: {name}")
        archive.extractall(target)
    for name, expected in files.items():
        check_file(target / name, expected)
    print(f"Restored and verified {len(files)} files at {target}", flush=True)

    if verify_results:
        child = "import runpy, sys; runpy.run_path(sys.argv[1])['audit_saved_runs']()"
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-c", child, str(Path(__file__).resolve())],
                       cwd=target, check=True)
        for name, expected in files.items():
            check_file(target / name, expected)
        print("All restored files still match the committed SHA-256 manifest after the audit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new destination directory")
    parser.add_argument("--verify-results", action="store_true", help="compile and recompute the saved results")
    args = parser.parse_args()
    restore(args.directory, args.verify_results)
