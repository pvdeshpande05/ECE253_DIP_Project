import sys
import pandas as pd, numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as L
d=pd.read_excel(sys.argv[1] if len(sys.argv)>1 else 'results.xlsx',sheet_name='Results')
raw=d[d.Combination=='raw'].set_index('Image').CER
d['raw']=d.Image.map(raw); d['dCER']=100*(d.raw-d.CER)
d['Type']=d.Image.str.extract(r'\d+_(\w+?)_bad')[0].str.title()
d['Diff']=pd.cut(d.raw,[0,.15,.4,10],labels=['Easy (raw CER < 0.15)','Medium (0.15-0.4)','Hard (> 0.4)']).astype(str)
order=['raw','glare','curvature','shading','glare+curvature','curvature+glare','glare+shading','shading+glare','curvature+shading','shading+curvature',
 'glare+curvature+shading','glare+shading+curvature','curvature+glare+shading','curvature+shading+glare','shading+glare+curvature','shading+curvature+glare']
F=lambda **k: Font(name='Arial',**k)
H=PatternFill('solid',fgColor='305496')
def hdr(ws,row=1):
    for c in ws[row]:
        if c.value is not None:
            c.font=F(bold=True,color='FFFFFF'); c.fill=H; c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
def body(ws,start=2,bold_last=False):
    for row in ws.iter_rows(min_row=start):
        for c in row: c.font=F(bold=(bold_last and c.row==ws.max_row))
wb=Workbook()
dt=wb.active; dt.title='Data'
dt.append(['Image','Product type','Combination','CER','Raw CER (same image)','dCER vs raw (pp)','Raw CER > 1 ?','Glare % masked'])
idx={c:i for i,c in enumerate(order)}
d2=d.assign(_o=d.Combination.map(idx)).sort_values(['Image','_o'])
for i,(_,r) in enumerate(d2.iterrows(),2):
    dt.append([r.Image,r.Type,r.Combination,float(r.CER),f'=SUMIFS($D:$D,$A:$A,A{i},$C:$C,"raw")',f'=100*(E{i}-D{i})',f'=IF(E{i}>1,"yes","no")',
               None if pd.isna(r['Glare % masked']) else float(r['Glare % masked'])])
    dt.cell(i,4).number_format='0.000';dt.cell(i,5).number_format='0.000';dt.cell(i,6).number_format='+0.0;-0.0;0.0';dt.cell(i,8).number_format='0.00'
body(dt); hdr(dt); dt.freeze_panes='A2'; dt.auto_filter.ref=f'A1:H{dt.max_row}'
for col,w in zip('ABCDEFGH',(22,12,28,9,12,12,10,10)): dt.column_dimensions[col].width=w
dt.row_dimensions[1].height=32
N=dt.max_row
ss=wb.create_sheet('Summary',0)
ss.append(['Combination','Artifacts','Mean CER (all 20 images)','Mean CER (excl. 3 images with raw CER > 1)','Mean dCER vs raw (pp)','Median dCER vs raw (pp) *','Images better than raw','Images worse than raw','Images unchanged','Rank (mean CER excl. outliers)','Mean time (s) *'])
med=d.groupby('Combination').dCER.median(); tm=d.groupby('Combination')['Time (s)'].mean()
rng=lambda col:f'Data!${col}$2:${col}${N}'
for i,c in enumerate(order,2):
    ss.append([c,0 if c=='raw' else len(c.split('+')),
      f'=AVERAGEIFS({rng("D")},{rng("C")},$A{i})',
      f'=AVERAGEIFS({rng("D")},{rng("C")},$A{i},{rng("G")},"no")',
      f'=AVERAGEIFS({rng("F")},{rng("C")},$A{i})',
      float(round(med[c],2)),
      f'=COUNTIFS({rng("C")},$A{i},{rng("F")},">0.05")',
      f'=COUNTIFS({rng("C")},$A{i},{rng("F")},"<-0.05")',
      f'=COUNTIFS({rng("C")},$A{i})-G{i}-H{i}',
      f'=RANK(D{i},$D$2:$D$17,1)', float(round(tm[c],2))])
    for col,fmt in ((3,'0.000'),(4,'0.000'),(5,'+0.0;-0.0;0.0'),(6,'+0.0;-0.0;0.0'),(11,'0.0')): ss.cell(i,col).number_format=fmt
body(ss); hdr(ss); ss.row_dimensions[1].height=58; ss.freeze_panes='B2'
for col,w in zip('ABCDEFGHIJK',(28,9,13,17,13,13,12,12,11,13,10)): ss.column_dimensions[col].width=w
ss.append([])
for n in ['dCER = 100 x (CER raw - CER combination); positive = better than raw. "Better/worse" ignore changes under 0.05 pp.',
 '* Median dCER and mean time are values computed in Python from the results (a conditional median needs array formulas); all other columns are live formulas over the Data sheet.',
 'Outliers: 2_can, 13_carton and 17_carton have raw CER above 1 (OCR output longer than the truth), which dominates plain means.',
 'Duplicates: shading+glare = shading, curvature+shading+glare = curvature+shading, shading+curvature+glare = shading+glare+curvature = shading+curvature on all 20 images (glare finds nothing once shading has run).']:
    ss.append([n]); ss.cell(ss.max_row,1).font=F(italic=True)
def matrix(title,col,cats,name):
    ws=wb.create_sheet(name); ws.append([title]); ws.append(['Combination']+cats)
    cnt=d[d.Combination=='raw'].groupby(col).size()
    ws.append(['Images in group']+[int(cnt.get(c,0)) for c in cats])
    p=d.pivot_table(index='Combination',columns=col,values='dCER',aggfunc='median').reindex(columns=cats)
    for c in order[1:]: ws.append([c]+[(None if pd.isna(p.loc[c,k]) else float(round(p.loc[c,k],1))) for k in cats])
    body(ws,3)
    for row in ws.iter_rows(min_row=4):
        for c in row[1:]: c.number_format='+0.0;-0.0;0.0'
    ws['A1'].font=F(bold=True,size=12); hdr(ws,2)
    ws.column_dimensions['A'].width=28
    for j in range(2,len(cats)+2): ws.column_dimensions[L(j)].width=22
    ws.append([]); ws.append(['Median dCER (pp) per group, computed in Python. Positive = better than raw.']); ws.cell(ws.max_row,1).font=F(italic=True)
matrix('Median dCER (pp) by product type','Type',['Bottle','Can','Carton','Pack'],'By product type')
matrix('Median dCER (pp) by how bad the raw OCR already is','Diff',['Easy (raw CER < 0.15)','Medium (0.15-0.4)','Hard (> 0.4)'],'By difficulty')
bi=wb.create_sheet('Best per image')
bi.append(['Image','Product type','Raw CER','Best combination','Best CER','dCER (pp)','Glare % masked','Curvature mode','Curvature max angle (deg)','Axis / image width'])
b=d.loc[d.groupby('Image').CER.idxmin()].set_index('Image')
cv=d[d.Combination=='curvature'].set_index('Image'); rw=d[d.Combination=='raw'].set_index('Image'); gl=d[d.Combination=='glare'].set_index('Image')
for im in sorted(b.index,key=lambda s:int(s.split('_')[0])):
    wd=int(rw.loc[im,'Output size'].split('x')[0])
    bi.append([im,b.loc[im,'Type'],float(rw.loc[im,'CER']),b.loc[im,'Combination'],float(b.loc[im,'CER']),float(100*(rw.loc[im,'CER']-b.loc[im,'CER'])),
               float(gl.loc[im,'Glare % masked']),cv.loc[im,'Curv. mode'],float(cv.loc[im,'Curv. max angle (deg)']),float(cv.loc[im,'Curv. center (px)']/wd)])
    r=bi.max_row
    for col,fmt in ((3,'0.000'),(5,'0.000'),(6,'+0.0;-0.0;0.0'),(7,'0.00'),(9,'0.0'),(10,'0.00')): bi.cell(r,col).number_format=fmt
last=bi.max_row
bi.append([]); bi.append(['Mean over images','',f'=AVERAGE(C2:C{last})','',f'=AVERAGE(E2:E{last})',f'=AVERAGE(F2:F{last})'])
for col,fmt in ((3,'0.000'),(5,'0.000'),(6,'+0.0;-0.0;0.0')): bi.cell(bi.max_row,col).number_format=fmt
body(bi,bold_last=True); hdr(bi); bi.row_dimensions[1].height=45
bi.append([]); bi.append(['"Best" is chosen using the truth text, so it is an upper bound, not something the pipeline can do on a new image.']); bi.cell(bi.max_row,1).font=F(italic=True)
for col,w in zip('ABCDEFGHIJ',(22,12,10,28,10,10,11,13,13,12)): bi.column_dimensions[col].width=w
fs=wb.create_sheet('Findings',1); fs.column_dimensions['A'].width=130
F_=[('Main patterns in the 320 runs (20 images x 16 combinations)',True),
('1. No fixed pipeline beats raw on a typical image. Excluding the 3 images with raw CER > 1, raw has the lowest mean CER (0.299); glare alone is level (0.304), curvature alone 0.324, every other combination is worse (0.34 to 0.41).',False),
('2. The plain means are misleading: glare looks best (0.340 vs raw 0.458) only because 17_carton (CER 1.97 -> 0.20, 12.5% of pixels masked) and 13_carton (1.05 -> 0.35) improve enormously.',False),
('3. Artifacts help when the raw OCR is already bad and hurt when it is good. Median dCER on Hard images (raw CER > 0.4, 7 images) is +11 to +13 pp for curvature and most combinations; on Easy images (raw < 0.15, 5 images) every combination except curvature alone (+0.2) has a negative median (-1 to -6 pp).',False),
('4. Shading is the risky step: alone it is worse than raw on 11 of 20 images (median -2 pp) and chains containing it are the worst fixed choices (mean dCER about -10 pp excluding outliers). It removes deletions (1105 -> 815 over all images) but adds substitutions (770 -> 1129).',False),
('5. Glare found something (>0% masked) on 12 of 20 images and nothing on any of the 5 cans. Where it masked 1% or more the effect is mixed: 11_bottle +7.8, 17_carton +176 pp, but 14_carton -8.1, 12_bottle -2.8, 16_carton -2.7.',False),
('6. Four combinations are duplicates: after shading, glare finds no saturated pixels, so shading+glare = shading, curvature+shading+glare = curvature+shading, shading+curvature+glare = shading+glare+curvature = shading+curvature (identical CER on all 20 images). Glare only matters when it runs before shading.',False),
('7. By product type: cartons gain most (curvature median +13 pp); cans only gain from the shading+curvature orders (+8.4); bottles and packs are roughly unaffected or worse (packs -22 pp with shading+curvature, mostly 7_pack).',False),
('8. Curvature detection problem: the estimated axis was far from the image middle on 3 images (6_pack 30%, 15_carton 32%, 7_pack 72% of the width). The unwrap keeps a symmetric window around the axis, so 36 to 45% of the image was discarded: 15_carton -22 pp, 7_pack -45 pp. 4 images (3 cans, 10_bottle) fell back to the default guess (mode auto-prior).',False),
('9. Upper bound: choosing the best combination per image would give mean CER 0.248 (median 0.163) against 0.458 / 0.298 for raw, but that uses the truth text, and for 4 images raw is already the best. A real selector has to decide per image, for example run glare only when it masks about 1% or more, and use curvature/shading only when the raw OCR looks poor.',False),
('Caveat: 20 images, 5 per product type, so single images (17_carton, 7_pack, 2_can) move group numbers a lot. Treat these as indications.',False)]
for t,bold in F_:
    fs.append([t]); c=fs.cell(fs.max_row,1); c.font=F(bold=bold,size=12 if bold else 10); c.alignment=Alignment(wrap_text=True,vertical='top')

wb.save(sys.argv[2] if len(sys.argv)>2 else 'results_summary.xlsx')
print('saved', sys.argv[2] if len(sys.argv)>2 else 'results_summary.xlsx')
