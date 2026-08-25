import pdfplumber

pdf = pdfplumber.open(r'archive\paper_versions\A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf')
page = pdf.pages[12]
chars = [c for c in page.chars if c['top'] < 210 and c['x0'] < 96.7 and c['top'] > 40]
print('chars left of axis:', len(chars))
for c in sorted(chars, key=lambda c: (round(c['top']), c['x0']))[:30]:
    print('  %r x0=%.1f top=%.1f font=%s' % (c['text'], c['x0'], c['top'], c.get('fontname')))

chars2 = [c for c in page.chars if 40 < c['top'] < 200]
print('chars in fig region:', len(chars2))

chars3 = [c for c in page.chars if 190 < c['top'] < 215]
print('chars below axis:', len(chars3))
for c in sorted(chars3, key=lambda c: (round(c['top']), c['x0']))[:40]:
    print('  %r x0=%.1f top=%.1f' % (c['text'], c['x0'], c['top']))
