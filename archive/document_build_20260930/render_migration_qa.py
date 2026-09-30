from pathlib import Path
import sys
from pdf2image import convert_from_path
from PIL import Image, ImageOps, ImageDraw

base = Path(__file__).resolve().parent
poppler = Path(r'C:\Users\KPP\.cache\codex-runtimes\codex-primary-runtime\dependencies\native\poppler\Library\bin')
for pdf_name in sys.argv[1:]:
    pdf = base / pdf_name
    pages = convert_from_path(str(pdf), dpi=60, poppler_path=str(poppler))
    cols = 5 if len(pages) > 20 else 4
    thumb_w = 350 if cols == 5 else 290
    thumb_h = 230 if cols == 5 else 415
    rows = (len(pages) + cols - 1) // cols
    sheet = Image.new('RGB', (cols * thumb_w, rows * (thumb_h + 24)), '#d5d5d5')
    d = ImageDraw.Draw(sheet)
    for i, page in enumerate(pages):
        img = ImageOps.contain(page.convert('RGB'), (thumb_w - 10, thumb_h - 10))
        x = (i % cols) * thumb_w + (thumb_w - img.width) // 2
        y = (i // cols) * (thumb_h + 24) + 5
        sheet.paste(img, (x, y))
        d.text(((i % cols) * thumb_w + 8, (i // cols) * (thumb_h + 24) + thumb_h), str(i + 1), fill='black')
    out = base / (pdf.stem + '_contact.png')
    sheet.save(out)
    print(out)
