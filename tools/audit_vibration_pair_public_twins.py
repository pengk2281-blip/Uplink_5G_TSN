"""Match at-risk grants to same-seed, same-site decisions using only pre-cut fields."""
import csv
from collections import Counter, defaultdict
import gzip
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "r20_6g_tsn/artifacts/vibration_pair_reserve_v1"
SECOND = 1_000_000_000


def rows(path):
    with gzip.open(path,"rt",encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            yield {key:int(value) for key,value in row.items()}


def signature(r):
    # Normalize epochs and serial origins, retaining clock phases, every
    # decision-local candidate mask, grant width, and SR/BSR publication age.
    cut = r["cut_ns"]
    fields = ("gw","order","pos","first_prb","mask","short_mask","mcs","bsr_upper",
              "bsr_lower","booked_since_bsr","wave","pending","pending_count","bsr_floor",
              "fresh_sr","original_target","target2056","width2056","width1028","width0")
    times = ("sr_sample","sr_public","bsr_sample","bsr_public","last_empty","last_issue","since")
    return (cut % (60 * SECOND), *(r[key] for key in fields),
            *(cut-r[key] if r[key]>=0 else None for key in times), r["issued"]-r["sr_serial"])


def examine(seed):
    folder = ROOT/str(seed)
    parts = defaultdict(list)
    for p in rows(folder/"short_parts.csv.gz"):
        parts[p["cut_ns"],p["order"],p["gw"]].append(p)
    # Short fragment offsets always exhaust a short-first grant prefix.
    targets = []
    for r in rows(folder/"grants.csv.gz"):
        if r["short"]>r["cap1028"]:
            targets.append(r)
    counts = {signature(r):Counter() for r in targets}
    witnesses = {k:{} for k in counts}
    for r in rows(folder/"grants.csv.gz"):
        k = signature(r)
        if k not in counts:
            continue
        kind = ("short_truncated" if r["short"]>r["cap1028"]
                else "other_payload_truncated" if r["used"]>r["cap1028"]
                else "all_payload_fits")
        counts[k]["matched"]+=1
        counts[k][kind]+=1
        witnesses[k].setdefault(kind,r["cut_ns"])
    for r in targets:
        key = (r["cut_ns"],r["order"],r["gw"])
        pp = parts[key]
        k = signature(r)
        yield dict(seed=seed,cut_ns=key[0],order=key[1],gw=key[2],
                   short_ids=" ".join(str(p["id"]) for p in pp),
                   earliest_born_minus_cut_ns=min(p["born_ns"] for p in pp)-key[0],
                   latest_sr_sample_minus_cut_ns=r["sr_sample"]-key[0],
                   latest_bsr_sample_minus_cut_ns=r["bsr_sample"]-key[0],
                   all_after_both_samples=int(all(p["born_ns"]>max(r["sr_sample"],r["bsr_sample"]) for p in pp)),
                   matched=counts[k]["matched"],short_truncated=counts[k]["short_truncated"],
                   other_payload_truncated=counts[k]["other_payload_truncated"],
                   all_payload_fits=counts[k]["all_payload_fits"],
                   example_fits_ns=witnesses[k].get("all_payload_fits"),
                   example_other_truncated_ns=witnesses[k].get("other_payload_truncated"))


if __name__=="__main__":
    result = [row for s in (1811,1812) for row in examine(s)]
    with (ROOT/"exact_public_matches.csv").open("w",newline="",encoding="utf-8-sig") as out:
        writer=csv.DictWriter(out,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
