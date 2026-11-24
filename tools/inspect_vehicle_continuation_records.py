"""Check independent robot job records against the existing first-grant byte budget."""
import argparse
import csv
import hashlib
import io
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from tools.replay_peer_width import minimum_widths, peer


ROOT = Path(__file__).resolve().parents[1]/"r20_6g_tsn/artifacts/vehicle_workcell_continuation_v1"
ARCHIVE = "https://darus.uni-stuttgart.de/api/access/datafile/457371"
SHA = "d52c5e77d9ab7cb5bb425985699f6d6cb460f4a113466f8bf28d156150a8892f"


def read_stuttgart():
    with urlopen(ARCHIVE, timeout=90) as response:
        raw = response.read()
    assert hashlib.sha256(raw).hexdigest() == SHA
    capacity = minimum_widths(28)
    width = bisect_left(capacity, peer.VEHICLE_BYTES)
    runs = {}
    samples = Counter()
    response_keys = Counter()
    with ZipFile(io.BytesIO(raw)) as zipped:
        for i in range(1,13):
            name = f"Data/Run-{i}.json"
            data = json.loads(zipped.read(name))
            timed = 0
            times = defaultdict(list)
            sizes = Counter()
            for task in data:
                actor = task["main_actor"]
                if not actor.startswith("RADr_") or task["task_type"] not in ("Move","Grip"):
                    continue
                if not (task["start_time"] and task["end_time"] and task["response"]):
                    continue
                reply = task["response"][actor]
                assert set(task["response"]) == {actor} and isinstance(reply,str)
                body = reply.encode("utf-8")
                sizes[len(body)] += 1
                decoded = json.loads(reply)
                response_keys.update(decoded.keys())
                times[actor].append(datetime.fromisoformat(task["end_time"]))
                timed += 1
            gaps = [round((b-a).total_seconds()*1000,3) for series in times.values()
                    for a,b in zip(sorted(series),sorted(series)[1:])]
            runs[name] = dict(timed_replies=timed, actors=len(times),
                              min_same_actor_end_gap_ms=min(gaps) if gaps else None,
                              adjacent_same_actor_end_gap_le_50ms=sum(d<=50 for d in gaps),
                              max_reply_text_B=max(sizes) if sizes else None)
            samples.update(sizes)
    return dict(url=ARCHIVE, sha256=SHA, work_records="physical experiment; Move/Grip with start, end and response",
                counted_bytes="UTF-8 length of inner stored response string; wire length and UE birth time unknown",
                fit_assumption="one reply alone with the reference IPv4/UDP header; actual per-task network contract unknown",
                width_PRB=width, public_first_target_IP_B=peer.VEHICLE_BYTES, first_capacity_IP_B=capacity[width],
                rows=sum(samples.values()), reply_text_B_range=[min(samples),max(samples)],
                sizes_B=dict(sorted(samples.items())), source_fields=response_keys,
                single_response_plus_28_fits=sum(n for size,n in samples.items() if size+28<=capacity[width]),
                runs=runs)


def read_warehouse():
    results = []
    for suffix in ("","_2"):
        filename = f"DEDICAT6G_Robot_KPIs_SmartWarehousing_OPERATIONAL{suffix}.csv"
        url = "https://zenodo.org/records/10793054/files/"+filename+"?download=1"
        with urlopen(url,timeout=45) as response:
            raw=response.read()
        text=raw.decode("utf-8-sig")
        dialect=csv.Sniffer().sniff(text[:1500],delimiters=";,\t")
        records=csv.DictReader(io.StringIO(text),dialect=dialect)
        counts=Counter()
        n=0
        for r in records:
            n+=1
            name=r["completed_service_name"].strip().split("/")[-1]
            if name:
                counts[name]+=1
        results.append(dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),rows=n,
                            fields=records.fieldnames,completed_service_entries=counts))
    return results


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warehouse",action="store_true")
    args=parser.parse_args()
    path = ROOT/("warehouse_fields.json" if args.warehouse else "independent_replies.json")
    result = read_warehouse() if args.warehouse else read_stuttgart()
    path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(path.name)
