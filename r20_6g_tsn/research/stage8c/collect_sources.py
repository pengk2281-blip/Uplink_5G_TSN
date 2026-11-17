"""Archive primary sources for a bounded novelty audit; never run a policy."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts' / 'stage8c_novelty' / 'sources'
SOURCES = [
    ('S01', 'Neely: Opportunistic Scheduling with Worst Case Delay Guarantees in Single and Multi-Hop Networks', '2011',
     'https://ee.usc.edu/stochastic-nets/docs/wc-delay-infocom2011.pdf', 'pdf', 'full_text'),
    ('S02', 'Hou and Kumar: Utility Maximization for Delay Constrained QoS in Wireless', '2009 v1',
     'https://arxiv.org/html/0908.0362v1', 'html', 'full_text'),
    ('S03', 'Hamdaoui and Ramanathan: (m,k)-Firm Deadlines / DBP', '1995',
     'https://minds.wisc.edu/bitstreams/15f52431-4cc7-4aa7-b397-070618182973/download', 'pdf', 'full_text'),
    ('S04', '3GPP TS 22.104 / ETSI TS 122 104', '16.5.0 Release 16',
     'https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/16.05.00_60/ts_122104v160500p.pdf', 'pdf', 'full_text'),
    ('S05', 'Fountoulakis et al.: Heterogeneous Time-Sensitive Traffic', 'arXiv 2109.04784 v2',
     'https://arxiv.org/html/2109.04784v2', 'html', 'full_text'),
    ('S06', 'Zhang et al.: Lyapunov-guided MARL for Delay-Sensitive Wireless Scheduling', 'arXiv 2411.01766 v1',
     'https://arxiv.org/html/2411.01766v1', 'html', 'full_text'),
    ('S07', 'Huang et al.: When Backpressure Meets Predictive Scheduling', 'MobiHoc 2014 author copy',
     'https://xinliu.engineering.ucdavis.edu/sites/g/files/dgvnsk9831/files/media/documents/mobihoc14_longbo.pdf', 'pdf', 'full_text'),
    ('S08', 'Shreedhar and Varghese: Efficient Fair Queuing Using Deficit Round-Robin', 'ToN 1996',
     'https://web.stanford.edu/class/ee384x/EE384X/papers/DRR.pdf', 'pdf', 'full_text'),
    ('S09', 'Choi: Rare-Event Analysis of Packet-Level Coding for URLLC via Virtual Queue', 'TWC 2023 / DOI 10.1109/TWC.2022.3215664',
     'https://digital.library.adelaide.edu.au/items/c9086b3c-b4d6-4898-ad9f-899021a27335', 'html', 'institutional_abstract_only'),
    ('S10', 'Burst error analysis of scheduling algorithms for 5G NR URLLC periodic deterministic communication', 'author institution copy',
     'https://www.ant.uni-bremen.de/sixcms/media.php/102/14005/conference.pdf', 'pdf', 'full_text'),
    ('S11', 'Zhou et al.: Dual-mode URLLC for Industrial Wireless Control', 'VTC 2022 / DOI 10.1109/VTC2022-Spring54318.2022.9860905',
     'https://research.aalto.fi/en/publications/dual-mode-ultra-reliable-low-latency-communications-for-industria/', 'html', 'institutional_abstract_only'),
    ('S12', 'Xue et al.: Time-Aware Traffic Scheduling with Virtual Queues in TSN', 'IFIP/IEEE IM 2021',
     'https://dl.ifip.org/db/conf/im/im2021short/211037.pdf', 'pdf', 'full_text'),
    ('S13', 'Wu and Li: On the Regularity and Fairness of Combinatorial Multi-Armed Bandit', 'ToN author copy, repository 2025/10',
     'https://bpb-us-e1.wpmucdn.com/sites.psu.edu/dist/a/136919/files/2025/10/ToN_Regularity2025.pdf', 'pdf', 'full_text'),
    ('S14', 'Achiam et al.: Constrained Policy Optimization', 'ICML 2017',
     'https://proceedings.mlr.press/v70/achiam17a.html', 'html', 'publisher_abstract_only'),
    ('S15', 'Stooke et al.: Responsive Safety in RL by PID Lagrangian Methods', 'ICML 2020',
     'https://proceedings.mlr.press/v119/stooke20a.html', 'html', 'publisher_abstract_only'),
    ('S16', 'Yang et al.: Burst-Aware TT Flow Scheduling with Enhanced Multi-CQF', 'ToN 2023 / DOI 10.1109/TNET.2023.3264583',
     'https://uwaterloo.ca/scholar/sites/ca.scholar/files/sshen/files/yang2023burst.pdf', 'pdf', 'primary_search_excerpt_only'),
]


def retrieve(source):
    sid, title, version, url, kind, scope = source
    row = dict(id=sid, title=title, version=version, url=url,
               review_scope=scope, retrieved=False)
    path = OUT / f'{sid}.{kind}'
    try:
        if path.exists():
            data = path.read_bytes()
            final_url = url
        else:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=35) as response:
                data = response.read()
                final_url = response.url
            if kind == 'pdf' and not data.startswith(b'%PDF'):
                raise ValueError(f'Expected PDF; received non-PDF after redirect to {final_url}')
            path.write_bytes(data)
        row.update(retrieved=True, final_url=final_url,
                   path=path.relative_to(ROOT.parent).as_posix(),
                   sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        if kind == 'pdf':
            from pypdf import PdfReader
            doc = PdfReader(path)
            row['pages'] = len(doc.pages)
            txt = OUT / f'{sid}.txt'
            txt.write_text('\n'.join(f'\n=== PDF page {i+1} ===\n'+p.extract_text()
                                     for i, p in enumerate(doc.pages)), encoding='utf-8')
    except Exception as exc:
        row['retrieval_error'] = str(exc)
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(retrieve, SOURCES))
    target = OUT.parent / 'source_register.json'
    target.write_text(json.dumps(dict(accessed_utc=datetime.now(timezone.utc).isoformat(),
        review_date='2026-10-04', scope='bounded primary-source search; not an exhaustive novelty certificate',
        sources=rows), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for row in rows:
        print(row['id'], row['retrieved'], row.get('pages', ''), row.get('retrieval_error', ''))


if __name__ == '__main__':
    main()
