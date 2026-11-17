"""Harmless heartbeat target for validating durable background execution."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Iterable


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=15.0)
    args = parser.parse_args(list(argv) if argv is not None else None)
    started = time.time()
    heartbeat = 0
    while time.time() - started < float(args.duration_seconds):
        heartbeat += 1
        atomic_json(args.heartbeat_path, {
            "schema": "jf-r20-durable-background-probe-v1",
            "state": "RUNNING",
            "pid": os.getpid(),
            "heartbeat": heartbeat,
            "elapsed_seconds": time.time() - started,
            "business_endpoint_accesses": 0,
            "training_updates": 0,
        })
        time.sleep(0.5)
    atomic_json(args.heartbeat_path, {
        "schema": "jf-r20-durable-background-probe-v1",
        "state": "COMPLETED",
        "pid": os.getpid(),
        "heartbeat": heartbeat,
        "elapsed_seconds": time.time() - started,
        "business_endpoint_accesses": 0,
        "training_updates": 0,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
