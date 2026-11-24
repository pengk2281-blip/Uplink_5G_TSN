"""Attach the registered second-grant rule to the original wave-first calendar."""

from pathlib import Path

from tools.compare_vibration_service import change


EXTRA_CS = Path(__file__).with_name("VibrationServiceInterval.cs")


def instrument(source):
    hooks = (
        ("OpenPacking(config,box);", "OpenPacking(config,box); OpenInterval(config,box);"),
        ("PackingChoice(mask,anchor,cut,order,ref best);",
         "PackingChoice(mask,anchor,cut,order,ref best); IntervalChoice(mask,cut,order,ref best);"),
        ("Serve(g,start,cut);", "Serve(g,start,cut); RecordIntervalGrant(cut,g);"),
        ("++positives;", "++positives; ++intervalPhase[IntervalPeriod(cut)].Requests;"),
        ("ClosePacking();", "ClosePacking(); CloseInterval(box);"),
    )
    for original, replacement in hooks:
        source = change(source, original, replacement)
    return source
