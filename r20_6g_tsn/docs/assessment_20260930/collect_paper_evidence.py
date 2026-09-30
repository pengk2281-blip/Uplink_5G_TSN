import hashlib
import json
from pathlib import Path
from pypdf import PdfReader

OUT = Path(__file__).parent
LOCAL = Path('C:/Users/KPP/Desktop/文献')
names = ['End-to-end_Flow_Scheduling_Optimization_for_Industrial_5G_and_TSN_Integrated_Networks.pdf',
         'DecAge_Decentralized_Flow_Scheduling_for_Industrial_5G_and_TSN_Integrated_Networks.pdf',
         'A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf',
         '5G Configured Grant Scheduling for Seamless Integration with TSN Industrial Networks.pdf']
inventory = []
for name in names:
    p = LOCAL / name
    reader = PdfReader(p)
    texts = ['\n=== PDF PAGE %d ===\n%s' % (i+1, page.extract_text()) for i, page in enumerate(reader.pages)]
    target = OUT / 'paper_sources' / (p.stem + '.txt')
    target.parent.mkdir(exist_ok=True)
    target.write_text('\n'.join(texts), encoding='utf-8')
    inventory.append({'source_path': str(p), 'pages': len(reader.pages),
                      'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                      'extracted_file': target.name})
(OUT / 'paper_inventory.json').write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(inventory, ensure_ascii=False, indent=2))
