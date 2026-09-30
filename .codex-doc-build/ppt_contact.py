from pathlib import Path
from PIL import Image, ImageDraw

root=Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\开题汇报\学校模板定稿')
nums=(7,8,9,11,12,13,14,16,21,23,24)
thumbs=[]
for n in nums:
    p=root/'qa-ppt'/f'slide-{n:02d}.png'
    im=Image.open(p).convert('RGB')
    im.thumbnail((450,260))
    can=Image.new('RGB',(460,285),'white')
    can.paste(im,((460-im.width)//2,5))
    ImageDraw.Draw(can).text((8,267),f'slide {n}',fill='black')
    thumbs.append(can)
cols=3
out=Image.new('RGB',(cols*460,((len(thumbs)+cols-1)//cols)*285),'#ddd')
for i,im in enumerate(thumbs):out.paste(im,((i%cols)*460,(i//cols)*285))
out.save(root/'ppt-contact.png')
