"""Measured paired outcomes only. Render from the sealed CSV files."""
import csv,os
from pathlib import Path
D=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(D/'mpl_cache')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
mpl.rcParams.update({'pdf.fonttype':42,'axes.unicode_minus':False})
def read(name):
    with (D/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def font(b=False):return FontProperties(fname='C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc')
def txt(x,y,s,n=11,c='#142E45',b=False,ha='left'):
    f.text(x,y,s,fontproperties=font(b),fontsize=n,color=c,ha=ha,va='center')
def box(x,y,w,h,c):
    f.add_artist(Rectangle((x,y-h/2),w,h,transform=f.transFigure,facecolor=c,edgecolor='none',zorder=-1))
navy='#14324B';gray='#587083';gold='#BE522D';green='#007C72';soft='#E9EFF2'
colors=[green,'#A7DCD4',soft,'#F8D1B8',gold,'#B8C0C8']
def code(r):
    if r['status']!='MEASURED':return 5
    if r['delta_hit']=='1':return 0
    if r['delta_hit']=='-1':return 4
    return 1 if float(r['adv'])>1e-10 else 3 if float(r['adv'])< -1e-10 else 2
f=plt.figure(figsize=(13,7.5),facecolor='white')
tabs={r['method']:r for r in read('summary.csv')}
rows=read('paired.csv')
txt(.04,.94,'保留学生计划，还是换入一次教师建议？',21,navy,True)
txt(.04,.883,'P 选形规则与开局蒸馏冻结    /    28 个诊断任务    /    112 架次    /    仅使用训练池',11,gray)
box(.04,.843,.92,.0018,'#CBD9E0')
txt(.04,.79,'A   同一任务在不同时间换入教师建议',14,navy,True)
txt(.04,.741,'每列对应同一任务，按 P 基线的实际结局分组。',10,gray)
groups=[('short','偏短'),('long','偏长'),('edge','贴边命中'),('inside','内部命中')]
p=.101; step=.0146; gap=.008
for g,name in groups:
    seq=sorted([r for r in rows if r['clock']=='48' and r['group']==g],key=lambda r:float(r['d0']))
    if not seq:continue
    txt(p+len(seq)*step/2,.672,name+' '+str(len(seq)),9,navy,True,'center')
    for r in seq:
        for j,t in enumerate(['48','576','816']):
            a=next(v for v in rows if v['seed']==r['seed'] and v['clock']==t)
            box(p,.590-.096*j,step-.0015,.087,colors[code(a)])
        p+=step
    p+=gap
for j,t in enumerate(['48 s','576 s','816 s']):txt(.087,.590-.096*j,t,10,navy,False,'right')
for j,l in enumerate(['救回','回报提高','回报不变','回报降低','丢失','未评价']):
    x=.044+(j%3)*.162;y=.286-(j//3)*.055
    box(x,y,.019,.026,colors[j])
    txt(x+.026,y,l,10,gray)
txt(.04,.166,'浅色表示命中状态未变，深色表示命中状态翻转。',10,gray)
box(.554,.492,.0011,.651,'#DDE7EC')
txt(.58,.79,'B   相对 P 基线的命中变化',14,navy,True)
r=tabs['I']
txt(.58,.741,'基线命中 '+r['hits']+'/28。学习方案按目标格留出，最多介入一次。',10,gray)
labels=[('Q1','固定 48 s'),('Q12','固定 576 s'),('Q17','固定 816 s'),('pooled','共享价值模型'),
        ('stage','按时刻拆分'),('penalty','加重丢失惩罚'),('guard','再加保护'),('direction','分方向'),('direction_guard','分方向加保护')]
for i,l in enumerate(['方法','介入','救回','丢失','净增']):
    txt([.58,.766,.827,.885,.946][i],.675,l,10,gray,True,'left' if i==0 else 'center')
for i,(k,l) in enumerate(labels):
    y=.613-.055*i
    if i in (3,6,8):box(.575,y,.395,.052,'#EEF5F7')
    a=tabs[k];v=int(a['net'])
    txt(.58,y,l,10,navy)
    for x,field,c in zip([.766,.827,.885],['chosen','win','loss'],[navy,green,gold]):
        txt(x,y,a[field],11,c,True,'center')
    txt(.946,y,(f'{v:+d}' if v else '0'),11,green if v>0 else gold if v<0 else gray,True,'center')
box(.04,.102,.92,.0018,'#CBD9E0')
z=read('fresh_v2/summary.csv')[0]
txt(.04,.054,f"另抽 {z['n']} 个新任务复测    原 P 与按时刻估值均命中 {z['online']}/{z['n']}，救回 {z['win']} 例，丢失 {z['lost']} 例。选择器需要在线教师。",11,navy,True)
for ext,dpi in [('png',180),('pdf',200),('preview.png',92)]:
    f.savefig(D/('paired_value.'+ext),dpi=dpi,bbox_inches=None)
plt.close(f)
