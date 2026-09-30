"""R210 (2026-09-14): the census is necessary -- an order-tight separation.

Motivation.  The paper's phase family has two members that differ in exactly one
respect: ABP (index-mod) consumes nothing but (device index, K), while DBP also
consumes the period census.  R207 measured the cost of that difference (~100x
construction time) and R184 measured a symptom of it (index-mod per-class
deviation reaching 19796 at the 40000-device ceiling).  Both are empirical.  This
probe supplies the theorem that explains them, so that "DBP needs the census"
stops being an engineering remark and becomes a provable necessity.

UPPER SIDE (P3 / R182e, re-verified here).  The dual-balanced rule DBP attains
per-class deviation <= 1 for every census.

LOWER SIDE (new).  Let any census-free rule s = f(index, K) in {0..K-1}^N be
fixed -- it sees the index and K and nothing else.  An adversary may then choose
the census.  Let it put every index sharing a slot value into ONE period class:

    M := max_k |{ i : s_i = k }|  >=  ceil(N / K)          (pigeonhole)

That class occupies a single slot, so its per-slot count vector is (M, 0, ..., 0)
against the balanced target M/K in every slot.  Its deviation from the balanced
target is therefore

    M (1 - 1/K)  >=  (N/K)(1 - 1/K)  =  Omega(N)   for fixed K >= 2,

whereas the balanced target is what P2/P3 promise.  The same adversary can be
applied to EVERY census-free rule, so no such rule escapes it.

Consequence.  For fixed K >= 2 the best possible census-free rule is Theta(N) in
the worst census while DBP is O(1): the census is not an implementation
convenience, it is the price of O(1) per-class balance.  R184's 19796 is then not
one unlucky adversarial draw but an instance of the law -- which is exactly what
the separation buys over the measurement.

Output: artifacts/legacy_5g/logs/census_separation.json + .md.  Read-only, zero simulation.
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
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
# R184's 5-period universe: >= K elements, so the adversary can label K distinct
# classes.  The theorem needs only that SOME census defeats a given census-free
# rule, so the universe choice is part of the adversary's freedom.
PROD_UNIVERSE = (1, 2, 5, 11, 20)
K_PROD = 4
N_GRID = (1000, 2000, 4000, 8000, 16000, 40000)


def _load_tool(name: str, filename: str):
    path = tool_path(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_ks = _load_tool("perturb_arrival_balance_ksweep_gate",
                 "perturb_arrival_balance_ksweep_gate.py")
_dual = _ks._dual


# ---- census-free rules: f(index, K) only, no census anywhere ---------------

def rule_index_mod(n: int, k: int) -> np.ndarray:
    return np.arange(n, dtype=int) % k


def rule_contiguous(n: int, k: int) -> np.ndarray:
    """Block rule: ceil(N/K) consecutive indices per slot."""
    size = -(-n // k)
    return np.minimum(np.arange(n, dtype=int) // size, k - 1)


def rule_stride(n: int, k: int) -> np.ndarray:
    """Stride rule: a different fixed permutation, still census-free."""
    return (np.arange(n, dtype=int) * 7 + 3) % k


def rule_random(n: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.randint(0, k, size=n)


RULES = {
    "index_mod": rule_index_mod,
    "contiguous": rule_contiguous,
    "stride": rule_stride,
    "random_s0": lambda n, k: rule_random(n, k, 0),
    "random_s1": lambda n, k: rule_random(n, k, 1),
}


def adversarial_census(slots: np.ndarray, k: int) -> np.ndarray:
    """Put every index sharing a slot value into ONE class.

    The class label is a period drawn from the universe, so the resulting census
    is a legal input to any phase rule (including DBP).
    """
    u = np.asarray(PROD_UNIVERSE, dtype=int)
    return u[np.asarray(slots, dtype=int) % u.size]


def per_class_deviation(periods: np.ndarray, slots: np.ndarray, k: int) -> int:
    """Worst per-class max-minus-min over the slots."""
    worst = 0
    for p in np.unique(periods):
        m = periods == p
        if not m.any():
            continue
        c = np.bincount(slots[m], minlength=k)
        worst = max(worst, int(c.max()) - int(c.min()))
    return worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = datetime.now()
    ns = (2000, 8000) if args.smoke else N_GRID
    k = K_PROD
    rows = []
    for n in ns:
        for name, fn in RULES.items():
            s = fn(n, k)
            adv = adversarial_census(s, k)
            m = int(np.bincount(s, minlength=k).max())
            rows.append({
                "n": int(n), "rule": name,
                "max_class_size_M": m,
                "M_ge_ceil_N_over_K": bool(m >= -(-n // k)),
                "class_deviation": m,                       # (M,0,...,0)
                "lower_bound_NK_1m1_K": float((n / k) * (1 - 1 / k)),
                "bound_holds": bool(m >= (n / k) * (1 - 1 / k)),
                "deviation_over_N": round(m / n, 4),
            })
        # DBP on the SAME adversarial censuses must stay O(1)
        for name, fn in RULES.items():
            s = fn(n, k)
            adv = adversarial_census(s, k)
            dbp = _dual(adv, k, universe=list(PROD_UNIVERSE), class_order="asc")
            rows.append({
                "n": int(n), "rule": "dbp_on_" + name,
                "max_class_size_M": int(np.bincount(s, minlength=k).max()),
                "class_deviation": per_class_deviation(adv, dbp, k),
                "is_dbp": True,
            })

    freedev = [r for r in rows if not r.get("is_dbp")]
    dbpdev = [r for r in rows if r.get("is_dbp")]
    # Theta(N) check: the ratio deviation/N should not vanish as N grows
    ratios = {}
    for name in RULES:
        v = [r["deviation_over_N"] for r in freedev if r["rule"] == name]
        if v:
            ratios[name] = {"min": min(v), "max": max(v)}
    out = {
        "protocol": {
            "probe": "R210 census-necessity separation theorem",
            "k": k, "universe": list(PROD_UNIVERSE),
            "rules_census_free": list(RULES),
            "generated_at": t0.isoformat(timespec="seconds"),
            "wall_s": round((datetime.now() - t0).total_seconds(), 2),
        },
        "verdicts": {
            "every_census_free_rule_exceeds_the_bound": bool(
                all(r["bound_holds"] for r in freedev)),
            "every_census_free_rule_hits_the_pigeonhole_M": bool(
                all(r["M_ge_ceil_N_over_K"] for r in freedev)),
            "dbp_stays_within_one_on_every_adversarial_census": bool(
                all(r["class_deviation"] <= 1 for r in dbpdev)),
            "theta_N_ratios": ratios,
            "max_dbp_deviation": max(r["class_deviation"] for r in dbpdev),
            "min_free_deviation_over_N": min(r["deviation_over_N"]
                                             for r in freedev),
        },
        "rows": rows,
    }
    (ROOT / "artifacts/legacy_5g/logs" / "census_separation.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")

    v = out["verdicts"]
    md = [
        "# R210 -- the census is necessary: an order-tight separation",
        "",
        "Any census-free rule `s = f(index, K)` faces an adversary that puts every",
        "index sharing a slot value into ONE period class.  That class has size",
        "`M >= ceil(N/K)` and occupies a single slot, so its per-class deviation is",
        "`M(1-1/K) >= (N/K)(1-1/K) = Omega(N)`, while DBP stays `O(1)`.",
        "",
        "| N | rule | max class size M | deviation | N/K(1-1/K) | bound holds | dev/N |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in freedev:
        md.append("| %d | %s | %d | %d | %.0f | %s | %.4f |" % (
            r["n"], r["rule"], r["max_class_size_M"], r["class_deviation"],
            r["lower_bound_NK_1m1_K"], r["bound_holds"], r["deviation_over_N"]))
    md += ["", "### DBP on the same adversarial censuses (upper side)",
           "", "| N | rule | per-class deviation |", "|---|---|---|"]
    for r in dbpdev:
        md.append("| %d | %s | %d |" % (r["n"], r["rule"],
                                        r["class_deviation"]))
    md += [
        "",
        "### Verdicts",
        "",
        f"- every census-free rule exceeds the bound: "
        f"**{v['every_census_free_rule_exceeds_the_bound']}**",
        f"- every census-free rule hits the pigeonhole size M >= ceil(N/K): "
        f"**{v['every_census_free_rule_hits_the_pigeonhole_M']}**",
        f"- DBP stays within 1 on EVERY adversarial census (max "
        f"{v['max_dbp_deviation']}): "
        f"**{v['dbp_stays_within_one_on_every_adversarial_census']}**",
        f"- smallest census-free dev/N over the grid: "
        f"**{v['min_free_deviation_over_N']}** (does not vanish with N, i.e. the "
        f"gap is a rate, not a constant)",
        "",
        "### What this buys over the measurement",
        "",
        "R184 reports index-mod worst per-class deviation 19796 at the 40000-device",
        "ceiling.  Read alone that is one unlucky adversarial census and invites the",
        "reply that a better census-free rule would do better.  The separation shows",
        "no census-free rule can: the adversary above is available against EVERY",
        "such rule, so 19796 is an instance of a Theta(N) law rather than an",
        "artefact.  The census is therefore the price of O(1) balance -- which is",
        "the theoretical content behind the state column of Table VII.1.",
        "", f"Generated {datetime.now().isoformat(timespec='seconds')}."]
    (ROOT / "artifacts/legacy_5g/logs" / "census_separation.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8")

    print("free rules exceed bound:", v["every_census_free_rule_exceeds_the_bound"])
    print("DBP <= 1 everywhere:", v["dbp_stays_within_one_on_every_adversarial_census"])
    print("min dev/N (free):", v["min_free_deviation_over_N"])
    print(f"saved artifacts/legacy_5g/logs/census_separation.json + .md ({out['protocol']['wall_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
