"""Attach read-only pre-decision observations to the archived packing executor."""

from pathlib import Path

from tools.compare_vibration_service import change


EXTRA_CS = Path(__file__).resolve().with_name("VibrationFiveObserver.cs")


def instrument(source):
    for hook, after in (
        ("OpenPacking(config,box);", "OpenFiveObserver(box);"),
        ("ClosePacking();", "CloseFiveObserver();"),
    ):
        source = change(source, hook, hook + " " + after)
    return change(source, "Plan(b,cut,bg);", "SnapshotFive(cut); Plan(b,cut,bg);")
