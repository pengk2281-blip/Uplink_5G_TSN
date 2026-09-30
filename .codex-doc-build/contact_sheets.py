from pathlib import Path
from PIL import Image, ImageDraw

root = Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\开题汇报\学校模板定稿')
for kind in ('proposal', 'review'):
    files = sorted((root / ('qa-' + kind + '-final')).glob('page-*.png'), key=lambda p: int(p.stem.split('-')[-1]))
    thumbs = []
    for path in files:
        im = Image.open(path).convert('RGB')
        im.thumbnail((310, 430))
        canvas = Image.new('RGB', (320, 455), 'white')
        canvas.paste(im, ((320-im.width)//2, 12))
        ImageDraw.Draw(canvas).text((10, 438), path.stem, fill='black')
        thumbs.append(canvas)
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    out = Image.new('RGB', (cols*320, rows*455), '#ddd')
    for i, im in enumerate(thumbs):
        out.paste(im, ((i % cols)*320, (i // cols)*455))
    out.save(root / ('contact-' + kind + '-final.png'))
