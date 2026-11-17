"""Read experiment 2, Figure 15 of Felix-Rendon et al. (2026), at native resolution."""

import argparse
import hashlib
import io
import itertools
import json
import math
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


SOURCE = "https://www.mdpi.com/2218-6581/15/6/102"
FIGURE = (
    "https://mdpi-res.com/robotics/robotics-15-00102/article_deploy/"
    "html/images/robotics-15-00102-g015.png"
)
FIGURE_SHA256 = "06270f3d7409daccbb8d45980344d058934b558aec9906e4caffbad67e439275"
OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "r20_6g_tsn/artifacts/agv_loaded_long_history_v1_20261115/beam_phases.json"
)
DIVIDER_ERROR_PX = 3
AXIS_ERROR_PX = 2
PHASES = (
    ("approach object", "operator task is received"),
    ("reach work zone", "robot is within 0.5 m of the object perimeter"),
    ("grasp object", "inverse-kinematics grasp sequence is complete"),
    ("exit work zone", "robot is detected outside the work zone"),
    ("reach target zone", "robot is within 0.5 m of the specified target"),
    ("release object", "inverse-kinematics gripper opening is complete"),
    ("exit target zone", "robot is 0.5 m beyond the target-zone boundary"),
)


def pixel_groups(mask):
    """Return inclusive extents of contiguous marked coordinates."""
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    groups = np.split(indices, np.where(np.diff(indices) != 1)[0] + 1)
    return [[int(group[0]), int(group[-1])] for group in groups]


def center(span):
    return sum(span) / 2


def seconds(pixel, origin, right):
    return 600 * (pixel - origin) / (right - origin)


def digitize_time(pixel, origin, right):
    # Vary each measurement independently. Omit unjustified synchronization
    # precision even when two panels appear visually identical.
    estimates = [
        seconds(p, zero, end)
        for p, zero, end in itertools.product(
            [pixel - DIVIDER_ERROR_PX, pixel + DIVIDER_ERROR_PX],
            [origin - AXIS_ERROR_PX, origin + AXIS_ERROR_PX],
            [right - AXIS_ERROR_PX, right + AXIS_ERROR_PX],
        )
    ]
    return {
        "center_s": round(seconds(pixel, origin, right), 3),
        "interval_s": [
            math.floor(min(estimates) * 100) / 100,
            math.ceil(max(estimates) * 100) / 100,
        ],
    }


def dominant_color(column):
    rgb, _ = Counter(map(tuple, column.tolist())).most_common(1)[0]
    return list(rgb)


def read_panel(rgb, dark, top_frame, bottom_frame, panel, robot):
    top, bottom = top_frame[1] + 3, bottom_frame[0] - 3
    dark_fraction = dark[top:bottom].mean(axis=0)
    lines = pixel_groups(dark_fraction > 0.4)
    if len(lines) != 8:
        raise ValueError(f"Expected two axes and six dividers for {panel}, got {lines}")
    ticks = [center(line) for line in lines]
    origin, right = ticks[0], ticks[-1]
    colors = [
        dominant_color(rgb[top:bottom, int((left + end) / 2)])
        for left, end in zip(ticks, ticks[1:])
    ]
    if len(set(map(tuple, colors))) != 7:
        raise ValueError(f"Seven distinct background bands expected in {panel}")
    entries = []
    for i, ((name, trigger), color, line, coordinate) in enumerate(
        zip(PHASES, colors, lines[:-1], ticks[:-1])
    ):
        entry = {
            "phase": i + 1,
            "name": name,
            "table_1_predicate": trigger,
            "background_rgb": color,
            "divider_span_x_px": None,
            "divider_center_x_px": None,
            "center_s": None,
            "interval_s": None,
        }
        if i:
            # Annotations have dash-dot separators several pixels wide.
            # Verify that the actual fill changes to the expected neighboring colors.
            adjacent = [dominant_color(rgb[top:bottom, x]) for x in (line[0] - 5, line[1] + 5)]
            if adjacent != [colors[i - 1], color]:
                raise ValueError(f"Color check failed near {line} in {panel}")
            entry.update(
                divider_span_x_px=line,
                divider_center_x_px=coordinate,
                **digitize_time(coordinate, origin, right),
            )
        entries.append(entry)
    return {
        "panel": panel,
        "robot": robot,
        "top_frame_y_span_px": top_frame,
        "bottom_frame_y_span_px": bottom_frame,
        "calibration": {
            "tick_0_s_x_span_px": lines[0],
            "tick_0_s_x_center_px": origin,
            "tick_600_s_x_span_px": lines[-1],
            "tick_600_s_x_center_px": right,
            "seconds_per_pixel": 600 / (right - origin),
        },
        "phase_entries": entries,
    }


def measure(data):
    digest = hashlib.sha256(data).hexdigest()
    if digest != FIGURE_SHA256:
        raise ValueError(f"Figure bytes differ from the audited publisher image: {digest}")
    with Image.open(io.BytesIO(data)) as image:
        rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    dark = rgb.max(axis=2) < 100
    frames = pixel_groups(dark.mean(axis=1) > 0.8)
    if len(frames) != 4:
        raise ValueError(f"Expected two rectangular frames, got horizontal lines {frames}")
    panels = [
        read_panel(rgb, dark, frames[0], frames[1], "a", 1),
        read_panel(rgb, dark, frames[2], frames[3], "b", 2),
    ]
    return {
        "source": {
            "article": SOURCE,
            "doi": "10.3390/robotics15060102",
            "experiment": "2: two robots carrying a rigid beam in Gazebo",
            "figure": 15,
            "raster_url": FIGURE,
            "sha256": digest,
            "size_px": [width, height],
            "references": ["Table 1", "Sections 3.5, 4 and 5.2", "Figure 15", "Data Availability Statement"],
        },
        "method": {
            "pixel_origin": "top left, zero indexed, original PNG",
            "calibration": "Each panel's left and right frame centers coincide with labeled 0 and 600 s ticks. Interpolate linearly.",
            "divider": "Dark vertical stripe at a verified change of dominant background color between adjacent phases.",
            "uncertainty": "Worst case over independent shifts of the divider and both axis ticks, then round interval limits outwards to 0.01 s. Covers pixel reading only.",
            "divider_radius_px": DIVIDER_ERROR_PX,
            "axis_tick_radius_px": AXIS_ERROR_PX,
        },
        "interpretation": {
            "clock": "The caption identifies both panels with the same cooperative trial. The two elapsed-time axes admit coarse comparison. No clock-offset measurement or per-robot timestamp series accompanies the figure.",
            "endpoints": "The first color band is already present at the 0 s frame. Color bands extend to the 600 s frame. The two frame limits are display bounds; the time of the initial instruction and final completion are unreported.",
            "semantics": "The colors annotate local operational phases of the simulation. The paper does not specify how boundary coordinates were produced from logs. Finite state predicates are from Table 1. Figure 15 gives no send, receive, repeat, or application acknowledgement timestamps.",
            "visibility": "The phase topics are described as communication between robots. Access to these messages at a gNB and an application-to-radio mapping would need independent evidence.",
        },
        "panels": panels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="use a local copy of the publisher PNG")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.image:
        data = args.image.read_bytes()
    else:
        request = urllib.request.Request(FIGURE, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read()
    result = measure(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
