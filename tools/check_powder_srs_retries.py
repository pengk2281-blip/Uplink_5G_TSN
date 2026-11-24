"""Link outdoor POWDER grants/CRC and pre-grant SRS; never transplant the field outcomes."""
import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'.research_scratch/kj1_event_harq_sources'
RECORD = 'https://zenodo.org/api/records/23717707/files/'
SIZE = 4389355520
WRAP = 20480
OFFSET = 315964800 - 18
HEADER = re.compile(rb'^([\dT:.-]+) \[SCHED +\] \[D\] \[\s*(\d+)\.(\d+)\]')
FIELDS = re.compile(rb'(\w+)=([^ ]+)')


def absolute(wall, frame, slot):
    mod = 20*int(frame)+int(slot)
    rough = (wall-OFFSET)*2000
    actual = mod+WRAP*round((rough-mod)/WRAP)
    assert abs(rough-actual)<100  # looser than scheduler processing/lead, much tighter than a wrap
    return actual


def read_log(member, ues):
    hdr=None
    dcis,blocks,crcs={},{},{}
    prior_srs=defaultdict(lambda: deque(maxlen=8))
    values=defaultdict(Counter)
    for line in member:
        if line.startswith(b'2026'):
            hdr=HEADER.match(line)
            continue
        if not hdr or not line.startswith((b'- UE PUSCH:',b'- UL PDCCH:',b'- CRC:',b'- SRS: ue=')):
            continue
        v=dict(FIELDS.findall(line.strip()))
        ue=v.get(b'c_rnti',v.get(b'rnti'))  # c-rnti is parsed from its final component.
        if ue not in ues or b'tc-rnti=' in line:
            continue
        wall=datetime.fromisoformat(hdr[1].decode()).replace(tzinfo=timezone.utc).timestamp()
        slot=absolute(wall,hdr[2],hdr[3])
        if line.startswith(b'- SRS:'):
            estimate=re.search(rb'1_layer: tpmi=\d+ sinr=\[([+-]?[\d.]+)\]dB',line)
            if estimate:
                z=float(estimate[1])
                prior_srs[ue].append((wall,slot,z))
                values[ue.decode()][z]+=1
            continue
        pid=int(v[b'h_id'])
        if line.startswith(b'- UL PDCCH:'):
            k=(ue,pid,slot)
            assert k not in dcis
            dcis[k]=dict(grant=wall,gs=slot,ndi=int(v[b'ndi']),mcs=int(v[b'mcs']),rv=int(v[b'rv']))
            dcis[k]['prior_tpmi_sinr']=next((z for ts,ss,z in reversed(prior_srs[ue])
                                             if 0<wall-ts<=.005 and ss<slot),None)
        elif line.startswith(b'- UE PUSCH:') and b'k2' in v:
            k=(ue,pid,slot)
            assert k not in blocks
            blocks[k]=dict(slot=slot,k2=int(v[b'k2']),size=int(v[b'tbs']),n=int(v[b'nrtx']),rv=int(v[b'rv']))
        elif line.startswith(b'- CRC:'):
            target=absolute(wall,*v[b'rx_slot'].split(b'.'))
            k=(ue,pid,target)
            assert k not in crcs
            sinr=v.get(b'sinr',b'')
            crcs[k]=dict(crc=wall,ok=v[b'crc']==b'ok',sinr=float(sinr[:-2]) if sinr.endswith(b'dB') else None)
    rows=[]
    for (ue,pid,slot),b in blocks.items():
        d=dcis.get((ue,pid,slot-b['k2']))
        r=crcs.get((ue,pid,slot))
        rows.append(dict(ue=ue.decode(),pid=pid,**b,d=d,r=r))
    stats=dict(grants=len(dcis),pusch=len(blocks),crc=len(crcs),logged_srs_sinr=values)
    linked=[]
    last={}
    for x in sorted(rows,key=lambda x:x['slot']):
        k=x['ue'],x['pid']
        d,r=x['d'],x['r']
        first=last.get(k)
        if (first and x['n']==1 and first['n']==0 and first['size']==x['size']
            and d and r and first['d'] and first['r'] and not first['r']['ok']
            and d['ndi']==first['d']['ndi'] and first['r']['crc']<d['grant']
            and first['slot']<x['slot'] and d['rv']==x['rv'] and first['d']['rv']==first['rv']):
            linked.append([first,x])
        last[k]=x
    return rows,linked,stats


def part(start,end):
    """Cache only requested raw ranges from the uncompressed outer TAR."""
    folder=CACHE/'powder23717707_ranges'
    folder.mkdir(exist_ok=True)
    cache=folder/f'{start}-{end}'
    if cache.exists():
        data=cache.read_bytes()
    else:
        span=f'{start}-{end}'
        req=Request(RECORD+'radio.tar/content?range='+span,headers={'Range':'bytes='+span})
        with urlopen(req,timeout=45) as r:
            assert r.status==206 and r.getheader('Content-Range')==f'bytes {span}/{SIZE}'
            data=r.read()
        assert len(data)==end-start+1
        cache.write_bytes(data)
    assert len(data)==end-start+1
    return data


class Remote(io.RawIOBase):
    def __init__(self,offset,size):
        self.offset,self.size,self.pos=offset,size,0

    def seek(self,pos,whence=0):
        self.pos=(0,self.pos,self.size)[whence]+pos
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self,buf):
        n=min(len(buf),self.size-self.pos)
        if n<=0:
            return 0
        pos=self.pos
        # Align small reads to pages to avoid one HTTP request per HDF5 node.
        page=65536
        if n<page:
            first=pos//page*page
            end=min(self.size,((pos+n+page-1)//page)*page)
        else:
            first,end=pos,pos+n
        data=part(self.offset+first,self.offset+end-1)
        buf[:n]=data[pos-first:pos-first+n]
        self.pos+=n
        return n


def radio_members():
    pos=0
    members={}
    while len(members)<2:
        m=tarfile.TarInfo.frombuf(part(pos,pos+511),'utf8','strict')
        if m.name in ('radio/run1.h5','radio/run2.h5'):
            members[int(m.name[9])]=(pos+512,m.size)
        pos+=512+((m.size+511)//512)*512
    return members


def audit_srs(f,rows,linked,ues):
    out={}
    for index,u in enumerate(ues):
        ue=u.decode()
        g=f[['ue_A','ue_B'][index]]
        assert int(g.attrs['rnti'])==int(ue,16)
        host=g['t_host_unix'][:]
        air=g['t_air_unix'][:]
        slots=g['abs_slot'][:]
        assert np.all(np.diff(slots)>0) and np.all(np.diff(air)>0)
        # Look up by air time; require the host copy strictly before the grant.
        def find(x, margin=0.0):
            if not x['d']:
                return None
            cutoff=x['d']['grant']-margin
            i=int(np.searchsorted(air,cutoff,side='left'))-1
            while i>=0 and cutoff-air[i]<=.005 and host[i]>=cutoff:
                i-=1
            if i<0 or not 0<cutoff-air[i]<=.005 or slots[i]>=x['d']['gs'] or host[i]>=cutoff:
                # A contemporaneous or later scheduler-slot snapshot is ineligible.
                while i>=0 and 0<cutoff-air[i]<=.005:
                    if slots[i]<x['d']['gs'] and host[i]<cutoff:
                        return i
                    i-=1
                return None
            return i
        first=[x for x in rows if x['ue']==ue and x['n']==0 and x['r'] and find(x) is not None]
        selected=[(a,b) for a,b in linked if a['ue']==ue and find(a) is not None and find(b) is not None]
        samples=[]
        # First chronologically linked failed block per terminal/run for raw I/Q readback.
        for a,b in selected[:1]:
            def sample(x):
                i=find(x)
                y=g['Y'][i]
                power=float(np.mean(abs(y)**2))
                assert np.isfinite(power) and power>0
                return dict(slot=int(slots[i]),air=float(air[i]),host=float(host[i]),
                            mean_squared_amplitude=power,tx_age_ms=1000*((x['slot']/2000+OFFSET)-air[i]))
            samples.append(dict(first=a,repeat=b,srs_first=sample(a),srs_repeat=sample(b)))
        bins=defaultdict(Counter)
        tpmi=defaultdict(Counter)
        low_tail=Counter()
        known=[x['r']['sinr'] for x in first if x['r']['sinr'] is not None and np.isfinite(x['r']['sinr'])]
        q25=float(np.quantile(known,.25)) if known else None
        for a,b in selected:
            x=a['r']['sinr']
            label='missing' if x is None else ('le0' if x<=0 else 'gt0')
            bins[label]['repeated']+=1
            bins[label]['ok']+=int(b['r']['ok'])
            y=a['d']['prior_tpmi_sinr']
            tpmi[str(y)]['repeated']+=1
            tpmi[str(y)]['ok']+=int(b['r']['ok'])
            if q25 is not None and x is not None and x<=q25:
                low_tail['repeated']+=1
                low_tail['ok']+=int(b['r']['ok'])
        gaps=Counter(b['slot']-a['slot'] for a,b in selected)
        # Stratify only by facts public before the first grant, separate from later CRC SINR.
        srs_before=[x['d']['prior_tpmi_sinr'] for x in first if x['d']['prior_tpmi_sinr'] is not None]
        both_measured=[(a,b) for a,b in selected if a['d']['prior_tpmi_sinr'] is not None]
        target=[(a,b) for a,b in selected if a['size']==261 and a['d']['mcs']==7]
        out[ue]=dict(n_srs=len(air),matched_first=len(first),failed_first=sum(not x['r']['ok'] for x in first),
            first_with_prior_srs_report=len(srs_before),first_prior_srs_db_bounds=[min(srs_before),max(srs_before)] if srs_before else [],
            repeats_with_prior_srs_report=len(both_measured),aligned_first_mcs7_and_261byte_repeats=len(target),
            failed_first_sinr_le0=sum(not x['r']['ok'] and x['r']['sinr'] is not None and x['r']['sinr']<=0 for x in first),
            paired=len(selected),ok=sum(b['r']['ok'] for _,b in selected),
            paired_with_0p5ms_guard=sum(find(a,.0005) is not None and find(b,.0005) is not None for a,b in selected),
            prior_tpmi_sinr_db=tpmi,first_crc_sinr_q25=q25,low_quartile_first_crc=low_tail,
            known_failed_crc_sinr=bins,spacing_half_ms=gaps,examples=samples)
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--radio',action='store_true')
    args=parser.parse_args()
    if args.radio:
        sys.path.insert(0,str(CACHE/'hdf_reader'))
        import h5py
        members=radio_members()
    path=CACHE/'powder23717707_config.tar.gz'
    assert hashlib.md5(path.read_bytes()).hexdigest()=='7810c812bed5aafd5dde20ac474b107b'
    result={}
    with tarfile.open(path) as t:
        for n in (1,2):
            ues=(b'0x4602',b'0x4606' if n==1 else b'0x4605')
            with gzip.GzipFile(fileobj=t.extractfile(f'config/run{n}_gnb.log.gz')) as fp:
                rows,linked,stats=read_log(fp,ues)
            stats.update(full_log_paired=len(linked),full_log_ok=sum(x['r']['ok'] for a,x in linked))
            if args.radio:
                with h5py.File(Remote(*members[n]),'r') as f:
                    stats['aligned']=audit_srs(f,rows,linked,ues)
            result[n]=stats
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
