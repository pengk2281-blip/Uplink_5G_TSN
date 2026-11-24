"""Compact complete UWiCORE source and match feed requests to press-report waves.

The binary has no header: little-endian <qqI is source ID, absolute time (ns),
and flow index. The flow index refers to the entries of source_meta.json.
"""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tools import prepare_infeed_workcell as feed
from tools import prepare_vehicle_workcell_peer as peer
from tools import prepare_workcell_gateways as frozen
from tools import replay_workcell_gateways as radio


ROOT = frozen.OUT.parent / "vehicle_workcell_infeed_overlap_v1"
LAYOUT = struct.Struct("<qqI")
SENDERS = {**frozen.GATEWAYS, **{f"AGV #{n}": 8 + n for n in range(1, 6)}, **feed.SENDERS}
PERIODIC = {"PressStatistics", "AGVStatusReport"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def routes():
    catalogue = read_json(frozen.FROZEN / "flows.json")
    contracts = read_json(frozen.FROZEN / "contracts.json")
    result = []
    for row in catalogue:
        if row["tx"] not in SENDERS:
            continue
        assert len(row["contracts"]) == 1
        c = contracts[row["contracts"][0]]
        size = c["size_raw"]
        result.append(dict(gateway=SENDERS[row["tx"]], src=row["tx"], dst=row["rx"], kind=row["message_type"],
                           size=size, ip_B=size + ((size-1)//radio.mira.MTU_PAYLOAD+1)*radio.mira.UDP_IPV4,
                           deadline_ns=round(c["deadline_ms"]*radio.MS), mode=c["communication_type"],
                           period_ms=c["period_ms"], reliability_percent=c["reliability_percent"],
                           confirmation=c["confirmation"].lower() == "true", source_count=row["count"]))
    assert {r["gateway"] for r in result} == set(range(17)) and len(result) == 48
    return sorted(result, key=lambda r: (r["gateway"], r["kind"], r["dst"]))


def match_pairs(notices, waves):
    clocks = sorted(waves)
    assert len(clocks) == 1143 and all(t == i * 60 * radio.SECOND for i, t in enumerate(clocks))
    for t, reports in waves.items():
        assert sorted(reports) == list(range(9))
    output = []
    total = 0
    for gw in sorted(notices):
        routes = notices[gw]
        first, second = [sorted(routes[i]) for i in (1, 2)]
        t1, t2 = ([v[0] for v in arm] for arm in (first, second))
        assert len(first) == len(second)
        for i, ((born1, id1), (born2, id2)) in enumerate(zip(first, second)):
            assert bisect_right(t2, born1-feed.DURATION) == bisect_right(t1, born2-feed.DURATION) == i
            assert bisect_left(t2, born1+feed.DURATION) == bisect_left(t1, born2+feed.DURATION) == i+1
            total += 1
            matches = []
            for b in (born1, born2):
                low = bisect_right(clocks, b - 500*radio.MS)
                high = bisect_left(clocks, b + feed.DURATION)
                matches.append(clocks[low:high])
            assert matches[0] == matches[1]
            if matches[0]:
                (wave,) = matches[0]
                output.append(dict(gateway=gw, ids=[id1,id2], born_ns=[born1,born2],
                                   deadline_ns=[born1+feed.DURATION,born2+feed.DURATION], wave_ns=wave,
                                   press_ids=[waves[wave][gw] for gw in range(9)]))
    output.sort(key=lambda x:(x["wave_ns"], x["born_ns"][0], x["gateway"]))
    assert total == 14975 and len(output) == 149 and len({v["wave_ns"] for v in output}) == 143
    return output


def build_inputs(out):
    archive = frozen.FROZEN / "Smart-Manufacturing-Dataset.zip"
    if frozen.sha256(archive) != frozen.ZIP_SHA:
        raise ValueError("UWiCORE source does not match frozen release")
    out.mkdir()
    flows = routes()
    lookup = {(r["src"].encode(),r["dst"].encode(),r["kind"].encode()):i for i,r in enumerate(flows)}
    txs = {r["src"].encode() for r in flows}
    path = out / "source.bin"
    counts = Counter()
    waves = defaultdict(dict)
    notices = defaultdict(lambda:defaultdict(list))
    phases = defaultdict(Counter)
    first, last = {}, {}
    segment_records = {s:{} for s in frozen.STARTS}
    segment_starts = {s:b*frozen.NS for s,b in frozen.STARTS.items()}
    previous_t, previous_id = -1, -1
    contract_checked = set()
    with path.open("xb", buffering=1<<20) as wr, ZipFile(archive) as z, z.open(frozen.MEMBER) as f:
        assert next(f).decode("utf-8-sig").strip().split(",") == list(feed.FIELDS)
        for total_rows, raw in enumerate(f,1):
            portion = raw.split(b",",3)
            if portion[2] not in txs:
                continue
            fields = raw.rstrip().split(b",")
            assert len(fields)==11
            num, t = int(fields[0]), frozen.ns(fields[1].decode())
            assert num > previous_id and t >= previous_t
            previous_id, previous_t = num,t
            code = lookup[tuple(fields[2:5])]
            r = flows[code]
            sig = (code, tuple(fields[5:]))
            if sig not in contract_checked:
                assert (fields[5].decode(),float(fields[6]),Decimal(fields[7].decode()),Decimal(fields[8].decode())*radio.MS,
                        Decimal(fields[9].decode()),fields[10].lower()==b"true") == (
                    r["mode"],r["period_ms"],r["size"],r["deadline_ns"],Decimal(str(r["reliability_percent"])),r["confirmation"])
                contract_checked.add(sig)
            wr.write(LAYOUT.pack(num, t, code))
            counts[code]+=1
            gw,kind=r["gateway"],r["kind"]
            first.setdefault(kind,(num,t))
            last[kind]=(num,t)
            if kind=="PressStatistics":
                assert gw not in waves[t]
                waves[t][gw]=num
            elif kind=="FeedRequest":
                arm=int(r["dst"].split()[1])
                notices[gw][arm].append((t,num))
            elif kind=="AGVStatusReport":
                per=100*radio.MS
                phases[gw][(t+per//2)%per-per//2]+=1
            for s,start in segment_starts.items():
                if start+radio.POSITION_OFFSETS[-1]-radio.PERIOD < t < start+radio.SOURCE_END:
                    segment_records[s][num]=(t-start,code)
        last_source_t=frozen.ns(raw.split(b",",2)[1].decode())
    assert total_rows==12_757_920 and all(counts[i]==r["source_count"] for i,r in enumerate(flows))
    pairs = match_pairs(notices,waves)
    write_json(out/"overlap_pairs.json",pairs)
    slices={}
    for s,start in segment_starts.items():
        # Compare all identities, including the five existing q3 carry-in AGV positions.
        original=peer.load_source(s)+feed.load_extra(feed.ROOT,s)
        ours=segment_records[s]
        assert set(ours)=={r.seq for r in original}
        for msg in original:
            b, code=ours[msg.seq]
            flow=flows[code]
            assert (b,flow["src"],flow["dst"],flow["kind"],flow["size"],b+flow["deadline_ns"]) == (
                msg.born,msg.origin,msg.destination,msg.kind,msg.size,msg.due)
        slices[s]=dict(start_ns=start,foreground_messages_including_carry=len(ours),
                      carry_ids=[n for n,(b,_) in ours.items() if b<0],
                      overlap_pairs=sum(start<=p["born_ns"][0]<start+radio.SOURCE_END for p in pairs))
    meta=dict(source_sha256=frozen.ZIP_SHA, source_member=frozen.MEMBER, original_total_rows=total_rows,
              clock="Original absolute production clock from dataset time zero, nanoseconds",
              final_original_time_ns=last_source_t, first_selected_time_ns=0,last_selected_time_ns=previous_t,
              selected_rows=sum(counts.values()),layout="<qqI",binary_sha256=frozen.sha256(path),flows=flows,
              first_last_by_kind={k:{"first":first[k],"last":last[k]} for k in first},
              total_pairs=14975,overlap_pair_count=len(pairs),
              press_waves=len(waves),overlap_wave_count=len({x["wave_ns"] for x in pairs}),
              overlap_pairs_sha256=frozen.sha256(out/"overlap_pairs.json"),
              phase_offset_ns_from_absolute_100ms_grid={i:dict(sorted(v.items())) for i,v in phases.items()},
              covered_archived_segments=slices)
    assert meta["first_selected_time_ns"]==min(v[1] for v in first.values())
    assert path.stat().st_size==meta["selected_rows"]*LAYOUT.size
    write_json(out/"source_meta.json",meta)
    return meta


def extract(root):
    """Verify the complete source before publishing any input for replay."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / "inputs"
    if target.exists():
        raise FileExistsError(f"Replay inputs already exist at {target}")
    with TemporaryDirectory(dir=root) as temp:
        staged = Path(temp) / "inputs"
        meta = build_inputs(staged)
        staged.rename(target)
    return meta


def iter_records(root=ROOT):
    out=Path(root)/"inputs"
    flows=read_json(out/"source_meta.json")["flows"]
    with (out/"source.bin").open("rb") as f:
        while chunk:=f.read(LAYOUT.size*65536):
            for num,t,k in LAYOUT.iter_unpack(chunk):
                r=flows[k]
                cls=radio.mira.MONITOR if r["kind"] in PERIODIC else radio.mira.HEAT
                yield peer.PeerRecord(cls,num,t,r["size"],r["gateway"],t+r["deadline_ns"],r["src"],r["dst"],r["kind"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT)
    meta=extract(parser.parse_args().out)
    print(meta["selected_rows"],meta["overlap_pair_count"],meta["overlap_wave_count"],meta["covered_archived_segments"])
