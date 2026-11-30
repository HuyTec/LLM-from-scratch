"""Cập nhật kết quả sơ đồ theo bộ tách hiện tại, giữ nguyên luồng trang đầu."""
import base64
import copy
from datetime import datetime
from pathlib import Path
import sys
import urllib.parse
import xml.etree.ElementTree as ET
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizer import Tokenizer, _bpe_chunks, _merge_pair
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

path = Path(__file__).with_name('BPE.drawio')
original = path.read_bytes()
document = ET.fromstring(original)
page = document.find('diagram')
model = page.find('mxGraphModel')
if model is None:
    model = ET.fromstring(urllib.parse.unquote(zlib.decompress(base64.b64decode(page.text), -15).decode()))
cells = {c.get('id'): c for c in model.iter('mxCell')}
prefix = 'd-vDm4Hl2zteHtTmFzf0-'
geometries = {key: ET.tostring(c.find('mxGeometry')) for key,c in cells.items() if c.find('mxGeometry') is not None}
edges = {key: ET.tostring(c) for key,c in cells.items() if c.get('edge') == '1'}

def value(number, text):
    cells[prefix + str(number)].set('value', text)

text = 'Rain falls on the quiet garden. Rain waters the small trees, and the garden stays cool.'
tokenizer = Tokenizer(text, level='subword')
assert tokenizer.vocab_size == 36
assert tokenizer.merges[:3] == [('t','h'), ('th','e'), ('R','a')]
value(340, 'Nếu hòa tần suất: chọn cặp xuất hiện trước trong các khối. Mỗi lượt chỉ chọn một cặp.')
value(333, 'Từ vựng ban đầu: 23 ký tự (có dấu cách) + <unk> = 24 đơn vị. Đếm trong từng khối × tần suất; không gộp qua ranh giới khối.')
value(242, '1. Tiền tách: giữ từ, khoảng trắng và từng dấu câu thành các khối riêng')
for c in cells.values():
    v=c.get('value','')
    for n in (1,2,3):
        if v == f'22 ký tự ban đầu + {n} token mới = {22+n} token':
            c.set('value',f'24 đơn vị ban đầu + {n} đơn vị mới = {24+n} đơn vị')
    if v == 'VOCAB (giữ toàn bộ token cũ)':
        c.set('value','TỪ VỰNG (giữ các đơn vị cũ)')
    if v == 'MERGES: lưu theo đúng thứ tự đã học':
        c.set('value','PHÉP GỘP: lưu theo thứ tự học')
value(430, 'LƯỢT 3: chọn (R, a) → Ra')
for left_id,right_id,pair in [(433,434,('R','a')),(437,438,('a','i')),(441,442,('i','n')),(445,446,('a','l')),(449,450,('l','l')),(453,454,('g','a'))]:
    value(left_id,pair[0]); value(right_id,pair[1])
value(462,'Ra')
value(464,'(t, h) → (th, e) → (R, a)')
value(467,'Rain')
value(470,'Ra');value(471,'i');value(472,'n')
for n in (473,474):
    value(n,'')
    c=cells[prefix+str(n)]
    c.set('style',c.get('style','')+';fillColor=none;strokeColor=none;')
value(476,'Rain: (R,a) và (a,i) được thay bằng (Ra,i); (i,n) giữ nguyên.')
value(479,'Trang này minh họa 3 lượt đầu; kết quả học đủ 12 lượt nằm ở trang 2.')
value(480,'Dừng khi đạt kích thước từ vựng mục tiêu, hết cặp hoặc tần suất lớn nhất < 2.')
value(481,'Khi mã hóa: chia khối như lúc học, áp dụng các phép gộp theo thứ tự đã học.')
value(482,'Không học thêm phép gộp trên tập kiểm định hay trên mỗi câu cần mã hóa.')
vprefix='xdchHP1y8wI_hJ4ol6M--'
cells[vprefix+'1'].set('value','TỪ VỰNG CUỐI — 36 đơn vị')
cells[vprefix+'2'].set('value','24 đơn vị ban đầu (có <unk> và dấu cách)')
cells[vprefix+'3'].set('value','&lt;unk&gt;  ␣  ,  .  R  a  c  d  e  f  g  h<br>i  l  m  n  o  q  r  s  t  u  w  y')
cells[vprefix+'4'].set('value','12 đơn vị mới — sau khi học xong')
for n,content in [(5,'th · the · Ra<br>Rai'),(6,'Rain · al · all<br>ga'),(7,'gar · gard<br>garde · garden')]:
    cells[vprefix+str(n)].set('value',content)
    cells[vprefix+str(n)].set('style',cells[vprefix+str(n)].get('style','')+';fontSize=11;html=1;')
cells[vprefix+'8'].set('value','Kết quả học đầy đủ')

# Giữ nguyên tất cả hình học và các đường nối trên trang người dùng đã bố trí.
assert geometries == {key: ET.tostring(c.find('mxGeometry')) for key,c in cells.items() if c.find('mxGeometry') is not None}
assert edges == {key: ET.tostring(c) for key,c in cells.items() if c.get('edge') == '1'}
page.text=None
for child in list(page):page.remove(child)
page.append(model)

result_page = ET.SubElement(document,'diagram',name='Kết quả học đầy đủ',id='bpe-full-result')
result_model=ET.SubElement(result_page,'mxGraphModel',grid='1',gridSize='10',page='0')
root=ET.SubElement(result_model,'root')
ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
fig,ax=plt.subplots(figsize=(15,13),dpi=130)
ax.set(xlim=(0,1200),ylim=(1030,0));ax.axis('off')
index=0
def box(value,x,y,w,h=28,fill='none',stroke='none',size=13,bold=False):
    global index
    index+=1
    style=f'html=0;whiteSpace=wrap;rounded=0;align=left;verticalAlign=middle;spacing=6;fontFamily=Helvetica;fontSize={size};fontStyle={int(bold)};fillColor={fill};strokeColor={stroke};'
    c=ET.SubElement(root,'mxCell',id=f'full-{index}',parent='1',vertex='1',value=value,style=style)
    ET.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=stroke,lw=.8))
    ax.text(x+6,y+h/2,value,va='center',fontsize=size*.68,fontfamily='DejaVu Sans',weight='bold' if bold else 'normal')

box('BPE — KẾT QUẢ KHỚP VỚI tokenizer.py',20,10,1150,45,size=22,bold=True)
box('Mục tiêu: 1.000 đơn vị. Thực tế: 36; dừng vì mọi cặp còn lại chỉ xuất hiện 1 lần.',20,65,1160)
box('Ban đầu: 23 ký tự (có dấu cách) + <unk> = 24. Học thêm 12 phép gộp → 36 đơn vị.',20,100,1160)
box('TỪ VỰNG VÀ MÃ ĐỊNH DANH',20,145,1160,35,size=17,bold=True)
for idx,token in sorted(tokenizer.itos.items()):
    shown='␣' if token==' ' else token
    box(f'{idx:02d}  →  {shown}',20+(idx%6)*193,190+(idx//6)*42,182,35,fill='#d5e8d4' if idx<24 else '#dae8fc',stroke='#82b366' if idx<24 else '#6c8ebf')
box('DANH SÁCH PHÉP GỘP THEO THỨ TỰ HỌC',20,465,1160,35,size=17,bold=True)
seqs=[list(chunk) for chunk in _bpe_chunks(text)]
for i,pair in enumerate(tokenizer.merges):
    counts=Counter(p for seq in seqs for p in zip(seq,seq[1:]))
    assert pair==counts.most_common(1)[0][0]
    merged=''.join(pair)
    box(f'{i+1:02d}. ({pair[0]}, {pair[1]}) → {merged}    |    tần suất {counts[pair]}    |    mã {tokenizer.stoi[merged]}',20+(i//6)*590,510+(i%6)*35,570,30)
    seqs=[_merge_pair(seq,pair) for seq in seqs]
remaining=Counter(p for seq in seqs for p in zip(seq,seq[1:]))
assert max(remaining.values())==1
box('VĂN BẢN SAU KHI ÁP DỤNG CÁC PHÉP GỘP',20,740,1160,35,size=17,bold=True)
tokens=tokenizer.split_tokens(text)
lines=[];line=''
for token in tokens:
    shown='['+('␣' if token==' ' else token)+'] '
    if len(line+shown)>112:lines.append(line);line=''
    line+=shown
if line:lines.append(line)
for i,line in enumerate(lines):box(line,20,790+i*32,1160,30,size=12)
box('␣ biểu diễn dấu cách. Đây là dãy sau tách; từ vựng vẫn giữ cả những đơn vị cũ như th, Ra, ga.',20,920,1160,32,size=12)
box('Luồng bước 3 trên trang đầu được giữ nguyên; trang này bổ sung kết quả cuối và mã định danh.',20,965,1160,32,size=12)
fig.savefig(path.with_name('BPE_ket_qua.png'),bbox_inches='tight',facecolor='white')
assert tokenizer.decode(tokenizer.encode(text))==text
backup=path.with_name('BPE.truoc-cap-nhat-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'.drawio')
backup.write_bytes(original)
ET.indent(document)
ET.ElementTree(document).write(path,encoding='utf-8',xml_declaration=True)
check=ET.parse(path)
for d in check.getroot().findall('diagram'):
    cs=list(d.iter('mxCell'));ids={c.get('id') for c in cs}
    assert len(ids)==len(cs)
    for c in cs:
        for key in ('parent','source','target'):
            assert c.get(key) is None or c.get(key) in ids
print('OK: 2 trang; 36 don vi; 12 phep gop; giu nguyen hinh hoc va duong noi trang 1.')
print('Backup:',backup)
