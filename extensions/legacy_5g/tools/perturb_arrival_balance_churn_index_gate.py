# -*- coding: utf-8 -*-
"""R185: membership-change maintenance via the O(P*K) DBP census index.

Context (C2' mechanism family, template B): Section III-F P5 claims that on
any join/leave/period reconfiguration the recomputed DBP table is
dual-balanced again after a single census re-index, and Section VII-D states
the signalling/complexity side.  The claim as written leaves open whether the
gNB must rewrite an O(N) device phase table on every membership change.  R185
closes that gap with an implemented + verified maintenance design:

  dbp_index_from_counts / dbp_slot_of (extensions/legacy_5g/tools/perturb_load_phase_control.py)
  reduce the DBP phase table to a census index of O(P) entries (each class
  stores q_c = n_c // k and its least-loaded residual slot tuple of length
  r_c = n_c mod k).  A membership change updates O(P*K) index entries from the
  changed per-class counts; every device then evaluates its slot in O(1) on
  demand from its (class, in-class rank) -- no O(N) table rewrite, no online
  randomisation, no budget reshuffle.

This gate verifies the design on churn streams (same semantics as R184:
random-position join/leave on a real_heavy {1,2,5} census, residue numbering)
plus a large-population end-of-list churn scenario (N ~= 30000):
  V1 on-demand evaluation == full recompute (_dual_balanced_slots) BITWISE
     on every device after every membership op;
  V2 the on-demand slots satisfy F1 AND F2 (total and per-class per-slot
     maxdev <= 1) after every op;
  V3 the maintenance index stays within P*(1+K) entries (P = |universe|) on
     every op -- the per-op work is bounded by the class census, not by N;
  V4 at N ~= 30000 the number of devices whose materialised phase would
     change in a single end-of-list churn op stays far below N (recorded max
     and per-op totals; gate: max single-op ratio < 0.01) -- the rewrite work
     an O(N) table implementation would do is avoided by the index.

Evidence: artifacts/legacy_5g/logs/perturb_arrival_balance_churn_index_gate.json.  Read-only
probe; the two helpers added to extensions/legacy_5g/tools/perturb_load_phase_control.py are
additive and default to the R182e/R184 behaviour (used here only).
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

import numpy as np  # noqa: E402


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_r170 = _load_tool("perturb_load_phase_control", "perturb_load_phase_control.py")
_ks = _load_tool("perturb_arrival_balance_ksweep",
                 "perturb_arrival_balance_ksweep_gate.py")

_dual = _r170._dual_balanced_slots
_census = _ks._census
_order = _ks._order
_counts = _ks._counts
_bounds = _ks._bounds
idx_from_counts = _r170.dbp_index_from_counts
slot_of = _r170.dbp_slot_of

U = (1, 2, 5)


def _on_demand_slots(periods: "np.ndarray", k: int, u: tuple) -> "np.ndarray":
    """O(N) verification scan; in deployment ranks come from the maintained
    per-class membership, not from a scan."""
    counts = {int(p): int((periods == p).sum()) for p in u}
    _order_p, idx = idx_from_counts(counts, k, universe=list(u))
    out = np.empty(int(periods.size), dtype=int)
    seen = {p: 0 for p in u}
    for i in range(int(periods.size)):
        p = int(periods[i])
        r = seen[p]
        seen[p] = r + 1
        out[i] = slot_of(p, r, k, idx)
    return out, idx


def _idx_entries(idx: dict) -> int:
    return sum(1 + len(extra) for (_q, extra) in idx.values())


def _run_stream(pops: list, k: int, u: tuple, smoke: bool,
                rng: "np.random.RandomState"):
    """Returns op summary for one churn stream (R184 semantics)."""
    prev = None
    changed_total = 0
    changed_max = 0
    idx_max = 0
    for op in range(300 if not smoke else 40):
        if pops and rng.rand() < 0.5:
            pops.pop(int(rng.randint(0, len(pops))))
        else:
            pops.append(int(rng.choice(u)))
        a = np.asarray(pops, dtype=int)
        full = _dual(a, k, universe=u)
        evals, idx = _on_demand_slots(a, k, u)
        if prev is not None:
            prefix = min(len(full), len(prev))
            d = int((full[:prefix] != prev[:prefix]).sum())
            d += abs(int(len(full)) - int(len(prev)))
            changed_total += d
            changed_max = max(changed_max, d)
        prev = full
        idx_max = max(idx_max, _idx_entries(idx))
        if not bool(np.array_equal(evals, full)):
            return {"ok": False, "op": op, "reason": "identity"}
        b = _bounds(a, _counts(a, evals, k, u), k)
        if not (b["total_ok"] and b["per_ok"]):
            return {"ok": False, "op": op, "reason": "bounds"}
    return {"ok": True, "ops": 300 if not smoke else 40,
            "changed_total": changed_total,
            "changed_max_per_op": changed_max,
            "idx_entries_max": idx_max}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    smoke = args.smoke
    rng = np.random.RandomState(185)
    t_all = time.time()
    streams = []
    for k in ((4, 8) if not smoke else (4,)):
        for seq in range(10 if not smoke else 1):
            base = _order(_census(rng, 3000, U, "real_heavy", k), k, U,
                          "residue")
            streams.append({"k": k, "seq": seq, "kind": "residue-arbitrary",
                            **_run_stream(base.tolist(), k, U, smoke, rng)})

    # large-population end-of-list churn (sequential device-ID allocation)
    scale = []
    for _rep in range(1):
        k = 4
        base = _order(_census(rng, 30000, U, "real_heavy", k), k, U,
                      "grouped")
        pops = base.tolist()
        prev = None
        changed_max = 0
        changed_total = 0
        idx_max = 0
        ok = True
        reason = ""
        for op in range(200 if not smoke else 30):
            if pops and rng.rand() < 0.5:
                pops.pop()  # highest device index leaves
            else:
                pops.append(int(rng.choice(U)))
            a = np.asarray(pops, dtype=int)
            full = _dual(a, k, universe=U)
            evals, idx = _on_demand_slots(a, k, U)
            if prev is not None:
                prefix = min(len(full), len(prev))
                d = int((full[:prefix] != prev[:prefix]).sum())
                d += abs(int(len(full)) - int(len(prev)))
                changed_total += d
                changed_max = max(changed_max, d)
            prev = full
            idx_max = max(idx_max, _idx_entries(idx))
            if not bool(np.array_equal(evals, full)):
                ok, reason = False, "identity"
                break
            b = _bounds(a, _counts(a, evals, k, U), k)
            if not (b["total_ok"] and b["per_ok"]):
                ok, reason = False, "bounds"
                break
        scale.append({"kind": "scale-end-of-list", "k": k,
                      "N_final": len(pops), "ops": 200 if not smoke else 30,
                      "ok": ok, "reason": reason,
                      "changed_total": changed_total,
                      "changed_max_per_op": changed_max,
                      "idx_entries_max": idx_max,
                      "changed_max_ratio":
                          round(changed_max / max(1, len(pops)), 6)})

    v1 = all(s["ok"] for s in streams)
    v2 = all(s["ok"] for s in streams)  # bounds asserted inside each stream
    Pmax = len(U) * (1 + (8 if not smoke else 4))
    v3 = all(s["idx_entries_max"] <= Pmax for s in streams + scale)
    sc = scale[0]
    v4 = bool(sc["ok"] and sc["changed_max_ratio"] < 0.01)
    gates = {
        "V1_ondemand_identity_all_ops": bool(v1),
        "V2_F1F2_after_every_op": bool(v2),
        "V3_index_entries_within_P_K_bound": bool(v3),
        "V4_scale_no_rewrite_changed_lt_1pct": bool(v4),
    }
    out = {
        "protocol": {
            "probe": "R185 membership-change maintenance via the O(P*K) DBP "
                     "census index (on-demand slots, no O(N) table rewrite)",
            "streams": "10 x k in {4,8} x 300 random-position ops "
                       "(residue ordering, real_heavy {1,2,5}) + scale "
                       "end-of-list scenario N~=30000 x 200 ops",
            "helpers": "dbp_index_from_counts / dbp_slot_of in "
                       "extensions/legacy_5g/tools/perturb_load_phase_control.py (R185, additive; "
                       "defaults reproduce the R182e/R184 behaviour)",
        },
        "streams": streams,
        "scale": scale,
        "gates": gates,
        "wall_total_s": round(time.time() - t_all, 1),
        "generated": datetime.now().strftime("%m/%d/%Y %H:%M:%S"),
    }
    out_path = ROOT / "artifacts/legacy_5g/logs" / "perturb_arrival_balance_churn_index_gate.json"
    out_path.write_text(json.dumps(out, indent=1, default=str),
                        encoding="utf-8")
    print(f"R185 wrote {out_path} (streams {len(streams)} + 1 scale, "
          f"wall {out['wall_total_s']}s)")
    print("R185 gates:", gates)
    return 0 if all(gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
