"""Durable scheduled-task wrapper for long local research processes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterable


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--working-directory", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--stdout", type=Path, required=True)
    parser.add_argument("--stderr", type=Path, required=True)
    parser.add_argument("--target-module", required=True)
    parser.add_argument("target_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(list(argv) if argv is not None else None)
    target_args = list(args.target_args)
    if target_args[:1] == ["--"]:
        target_args = target_args[1:]
    args.stdout.parent.mkdir(parents=True, exist_ok=True)
    args.stderr.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", args.target_module, *target_args]
    atomic_json(args.status, {
        "schema": "jf-r20-persistent-task-wrapper-v1",
        "state": "WRAPPER_STARTED",
        "wrapper_pid": os.getpid(),
        "target_module": args.target_module,
        "working_directory": str(args.working_directory),
    })
    with args.stdout.open("w", encoding="utf-8") as stdout, args.stderr.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            command,
            cwd=str(args.working_directory),
            stdout=stdout,
            stderr=stderr,
        )
        atomic_json(args.status, {
            "schema": "jf-r20-persistent-task-wrapper-v1",
            "state": "TARGET_RUNNING",
            "wrapper_pid": os.getpid(),
            "target_pid": process.pid,
            "target_module": args.target_module,
            "working_directory": str(args.working_directory),
        })
        return_code = process.wait()
    atomic_json(args.status, {
        "schema": "jf-r20-persistent-task-wrapper-v1",
        "state": "TARGET_FINISHED" if return_code == 0 else "TARGET_FAILED",
        "wrapper_pid": os.getpid(),
        "target_pid": process.pid,
        "target_module": args.target_module,
        "return_code": return_code,
        "working_directory": str(args.working_directory),
    })
    return int(return_code)


if __name__ == "__main__":
    raise SystemExit(main())
