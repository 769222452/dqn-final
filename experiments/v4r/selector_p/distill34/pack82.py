"""Package only R38 versus R17, including all aggregate data needed to redraw the figures."""
from style82 import *
from paired82 import A,B,difference,coverage,curve
from outcomes82 import outcomes,switches
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
from xml.etree import ElementTree as ET
import io,zipfile
import paired82,style82,outcomes82
HERE=Path(__file__).resolve().parent

def stats():
    out=[]
    for i,edges in enumerate((ED,EV)):
        for j,(l,h)in enumerate(zip(edges[:-1],edges[1:])):
            p,q=[v.take(j,axis=1-i)for v in (A,B)]
            se=np.sqrt(((p*(100.-p)+q*(100.-q))/99.).sum())/len(p)
            z=dict(group=('D_km','V_mps')[i],lo=l,hi=h,n_each=len(p)*100,
                   fixed38_pct=p.mean(),morph17_pct=q.mean(),difference_pp=(q-p).mean(),
                   approx_low_pp=(q-p).mean()-1.96*se,approx_high_pp=(q-p).mean()+1.96*se)
            out.append(z)
    out2=[]
    for k in range(1,101):
        w=dict(threshold_pct=k)
        for tag,m in zip(KEYS,(A,B)):
            p=m/100;z=1.959963984540054
            lower=(p+z*z/200.-z*np.sqrt(p*(1.-p)/100.+z*z/40000.))/(1.+z*z/100.)
            w[tag]=int((m>=k).sum());w[tag+'_Wilson_lower']=int((100*lower>=k).sum())
        w.update(common=int(((A>=k)&(B>=k)).sum()),only_fixed=int(((A>=k)&(B<k)).sum()),
                  only_morph=int(((A<k)&(B>=k)).sum()))
        out2.append(w)
    check(out2[89]=={'threshold_pct':90,'fixed38':61,'fixed38_Wilson_lower':29,'morph17':151,
           'morph17_Wilson_lower':110,'common':61,'only_fixed':0,'only_morph':90},'threshold')
    for p,seq in [('profiles.csv',out),('coverage.csv',out2)]:
        with (DATA/p).open('w',encoding='utf-8-sig',newline='')as file:
            writer=csv.DictWriter(file,fieldnames=list(seq[0]))
            writer.writeheader();writer.writerows(seq)
    check(info['higher']==397 and info['lower']==7 and info['equal']==246,'grid totals')
    check(info['positive_holm']==215 and info['negative_holm']==0,'corrected tests')
    check(sum(map(int,A.flat))==17317 and sum(map(int,B.flat))==26731,'group totals')
    check(len(rows('matching'))==650 and info['same_l2_seed_count']==info['same_target_count']==0,'pair design')

def multi():
    # Redraw directly into a multipage vector PDF without composing PNG images.
    fn=PAPER/'固定与变构_八幅组图.pdf'
    with PdfPages(fn,metadata={'Title':'固定与变构策略的任务覆盖及误差分析','Creator':'L2 maps'}) as pdf:
        def send(f,title):
            pdf.savefig(f,dpi=600);plt.close(f)
        d=style82.dump
        try:
            for mod in (style82,paired82,outcomes82):mod.dump=send
            for fn0 in (main,difference,coverage,curve,matrix,endpoint,outcomes,switches):fn0()
            check(pdf.get_pagecount()==8,'pages')
        finally:
            for mod in (style82,paired82,outcomes82):mod.dump=d
    return fn
def accept(p):
    b=p.read_bytes()
    if p.suffix=='.pdf':
        check(b.startswith(b'%PDF')and b'%%EOF'in b[-64:]and b'/FontFile2'in b and b'/Subtype /Image'not in b,p)
    if p.suffix=='.svg':
        doc=ET.parse(p).getroot()
        check(not any(n.tag.endswith('}image') for n in doc.iter())and '目标'.encode()in b or '实际'.encode()in b or '达标'.encode()in b,'svg')
        check(b'<image'not in b,'embedded image')
    if p.suffix=='.png':
        with Image.open(p)as im:
            check(min(im.info['dpi'])>599 and im.width>2300,'PNG DPI')
            im.verify()
    if p.suffix in ('.txt','.py','.csv','.json','.svg'):
        for bad in ('morph03','新版变构','R03','matched_R38','同任务固定','第 3 轮'):
            check(bad.encode() not in b,'wrong version in archive '+str(p))
    return b
def run():
    stats()
    (PAPER/'图注与汇报要点.txt').write_text(NOTES.strip()+'\n',encoding='utf-8-sig')
    pdf=multi()
    result=PAPER/'固定R38与变构R17_中文论文图.zip'
    check(not result.exists(),'retain prior ZIP')
    files=[p for p in sorted(PAPER.iterdir())if p.suffix in ('.png','.pdf','.svg')and p!=pdf]
    check(len(files)==33 and len({p.stem for p in files})==11,'figure count')
    rest=[pdf,PAPER/'图注与汇报要点.txt']+sorted(DATA.glob('*.csv'))+[DATA/'source.json']
    rest.extend([HERE/x for x in ('style82.py','paired82.py','outcomes82.py')])
    checks=[]
    with zipfile.ZipFile(result,'x',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for p in rest+files:
            folder=''if p==pdf else {'.png':'PNG_600dpi/','.pdf':'PDF_矢量/','.svg':'SVG_矢量/','.csv':'数据/','.json':'数据/'}.get(p.suffix,'')
            path=folder+p.name
            b=accept(p)
            z.writestr(path,b);checks.append((hashlib.sha256(b).hexdigest(),path))
        z.writestr('校验值.txt',''.join(h+'  '+name+'\n' for h,name in checks))
    with zipfile.ZipFile(result)as z:
        check(z.testzip()is None and len(z.namelist())==len(checks)+1,'archive')
        for h,name in checks:check(hashlib.sha256(z.read(name)).hexdigest()==h,name)
    print(result,result.stat().st_size,hashlib.sha256(result.read_bytes()).hexdigest())
NOTES="""
固定构型与变构策略的任务覆盖及误差分析

汇报建议
先看图 1 的目标区域，再看图 3 的共同达标区和仅变构达标区，最后用图 7 区分实际飞行终点与目标命中。若时间紧，可用“横排双图”代替图 1。图中“固定构型”均为新版固定 R38，“允许变构”或“变构”均为旧版变构 R17。

样本与配对
每组 65,000 次 L2 扰动仿真。目标航程为 2,075–2,400 km，目标末速为 1,175–1,800 m/s。每格 12.5 km × 25 m/s，共 26 × 25 格，每格各 100 例。任务需正常飞完 1,200 s 且不违反物理约束，航程误差绝对值不超过 5 km、末速误差绝对值不超过 25 m/s。
主要比较单位为相同目标区间的 650 对网格。两批记录没有完全相同的目标坐标或共同的扰动种子。附加核查仅用两个目标坐标，在同一网格内求解最小总距离的一对一分配。先将两个坐标差分别除以 5 km 和 25 m/s，再计算欧氏距离，匹配时未读取命中结果。匹配后两项目标的平均绝对差为 0.64 km 和 2.04 m/s，95 分位数为 1.96 km 和 6.04 m/s。每组原样本全部保留，重新排序不改变网格均值。不同扰动下的近邻任务无法解释为相同环境下的逐例救回。
两组的训练版本也不同。结果可比较这两套冻结策略的经验表现，不能单独证明变构的因果效应，也不能把未命中区认定为物理不可达区。

图 1　目标航程与末速共同变化时的任务命中率。
上排为固定和变构策略，黑色与白色等值线分别表示 50% 和 90%。色块使用各格实测比例，无补点、无平滑。等值线在网格中心间线性插值，外缘半格沿用最近格值。下排按航程及末速汇总，每个航程组 2,500 例，每个末速组 2,600 例。固定组命中 17,317 例（26.64%），变构组命中 26,731 例（41.12%），相差 14.48 个百分点。

图 2　相同任务网格内的命中率差异。
（a）色值为变构组减固定组，单位为百分点。（b）虚线表示两组相等。多个网格的命中率完全重叠时用稍大的点表示。650 格中，397 格变构较高，246 格相等，7 格固定较高。（c）、（d）按目标航程和末速汇总，两者最大的平均差值分别为 23.52 和 24.46 个百分点，出现在 2,337.5–2,350 km 和 1,325–1,350 m/s 的分组内。
图 1、2 线图的色带均为按网格分层计算的近似 95% 点态置信区间。等权合并时，采用格内二元指标的样本方差除以样本数，再将各格方差相加并除以格数平方。差值区间按两组独立样本计算，未把近邻任务视为同一扰动。区间只反映本次抽样波动，不含重复训练的变异。作为补充，每格按独立样本做双侧 Fisher 精确检验，经 Holm 法控制 650 次比较的家族错误率为 0.05。215 格变构较高且通过校正，反向为 0 格。没有通过检验不代表两者等效。

图 3　达到相同命中率阈值的任务区域及末速总宽度。
50% 阈值下两组共同达标 173 格，仅变构达标 112 格。90% 阈值下两组共同达标 61 格，仅变构达标 90 格。两个阈值均无仅固定构型达标的网格。下排把每个航程区间内达到阈值的末速格数乘以 25 m/s，表示实测达标区的总宽度。保留断开的区间，不跨空白格连成包络。

图 4　命中率门槛与网格覆盖范围对抽样不确定性的敏感性。
（a）按每格观测比例计数。（b）按每格二项比例的双侧 95% Wilson 区间下限计数。阈值为 90% 时，按观测值分别得到 61 格和 151 格，按区间下限分别得到 29 格和 110 格。这里采用逐格区间，不能解释为整片区域的联合 95% 可靠性保证。

图 5　终端误差超出容差的方向。
上、下两行分别为固定与变构策略。从左至右依次统计航程偏短超过 5 km、航程偏长超过 5 km、末速偏低超过 25 m/s 和末速偏高超过 25 m/s。仅在正常结束时确定误差方向，分母保留每格全部 100 例。同一条飞行可以同时出现航程和末速超差，四列不可相加。

图 6　不同目标航程和末速下的任务结局。
五类结果互斥。固定组和变构组按命中、仅航程超差、仅末速超差、两项均超差、未完成排序的任务数分别为（17,317，1,710，2,786，42,874，313）和（26,731，3,355，2,417，32,374，123）。每组分母为 65,000。

图 7　实际飞行终点分布与终端绝对误差的累计分布。
只使用正常完成的 64,687 和 64,877 次仿真。上排按实际航程和实际末速统计每格任务数，正值采用对数色标，空白表示零。下排给出绝对误差在横坐标以内的比例，横轴在容差内线性、容差外对数显示。竖虚线为原航程和末速容差。固定与变构两组的航程绝对误差中位数分别为 22.21 km 和 7.45 km，末速绝对误差中位数分别为 96.02 m/s 和 34.05 m/s。两项单独达标的比例不能直接当作联合命中率。

图 8　变构动作次数及其在目标空间中的分布。
本图只分析允许变构的策略，固定构型组变构次数均为零。（a）按目标格汇总 n_switches，每格 100 例。（b）仅分析完整飞行，按命中与未命中分别归一化，柱宽分组为 0–4 次、5–9 次，以此类推。两组变构次数中位数分别为 18 次和 10 次。（c）、（d）实线为各组中不同网格平均次数的中位数，阴影为四分位区间。任务难度和控制需求同时影响次数及成败，不宜解读为变构越频繁越好。

文件说明
单图 A、B 和双图对应图 1 上排。数据文件 grids.csv 逐格记录两组计数，Donly、Vonly、both 分别为仅航程、仅末速、两项均超差。n_switch 为格内变构次数总和。matching.csv 给出目标匹配偏差，profiles.csv 为分组曲线，coverage.csv 为各阈值下的覆盖格数，endpoints.csv、errors.csv 和 switches.csv 分别为实际终点计数、误差累计计数和变构次数分布。source.json 保存两套策略的身份与原始文件校验值。
解压后在安装了宋体、Times New Roman、NumPy 和 Matplotlib 的环境中，依次运行 style82.py、paired82.py、outcomes82.py 即可从随附汇总数据重新绘制单幅图。PDF 与 SVG 均为矢量格式。PNG 分辨率为 600 dpi。
"""
if __name__=='__main__':run()
