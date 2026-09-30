"""Resolve maintained and archived legacy probes without duplicate wrappers."""
from functools import lru_cache
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def registry():
    return json.loads((Path(__file__).parent / 'tool_registry.json').read_text(encoding='utf-8'))


def tool_path(filename):
    name = Path(filename).name
    try:
        path = ROOT / registry()[name]
    except KeyError as exc:
        raise FileNotFoundError(f'Unregistered legacy probe: {filename}') from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path
