"""Publication figures with captions separated from the graphics. No personal paths in ZIP."""
import csv,sys,zipfile,hashlib,struct,json
from xml.etree import ElementTree as ET
from PIL import Image
from journal81 import *
from journaldata81 import read,check
def horizontal():
    f=canvas(184,84)
    for i,key in enumerate(KEYS[:2]):
        a=axes(f,15.1+82*i,12.8,67.5,63.4)
        z=mesh(a,M[key+'_hit'],overlay=True)
        tag(a,('(a)  固定构型','(b)  允许变构')[i])
    colorbar(f,z,167.4,12.8,63.4)
    dump(f,'双图_固定与变构')
def verify(p):
    b=p.read_bytes()
    if p.suffix=='.pdf':
        check(b.startswith(b'%PDF')and b'%%EOF'in b[-64:] and b'/FontFile2'in b and b'/Subtype /Image' not in b,'check vector PDF '+str(p))
    elif p.suffix=='.svg':
        svg=ET.parse(p).getroot()
        check(svg.tag.endswith('}svg')and not any(n.tag.endswith('}image')for n in svg.iter()),'embedded image')
    elif p.suffix=='.png':
        with Image.open(p)as im:
            check(im.width>=2300 and min(im.info['dpi'])>599,'low resolution')
            im.verify()
    return hashlib.sha256(b).hexdigest()
def release():
    label=PAPER/'图注与口径.txt'
    label.write_text(CAPTION.strip()+'\n',encoding='utf-8-sig')
    files=[p for p in sorted(PAPER.iterdir()) if p.suffix in ('.pdf','.png','.svg')]
    check(len(files)==30 and len({p.stem for p in files})==10,'figure count')
    check(len(read(PAPER/'counts.json')['studies'])==3,'studies')
    files+=[label,PAPER/'grid650.csv',PAPER/'counts.json',PAPER/'profiles51.csv']
    digest={p.name:verify(p)for p in files}
    archive=PAPER/'中文论文图_全部.zip'
    check(not archive.exists(),'preserve existing archive')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            folder={'.png':'PNG_600dpi/','.pdf':'PDF_矢量/','.svg':'SVG_矢量/','.txt':''}.get(p.suffix,'统计数据/')
            z.write(p,folder+p.name)
        z.writestr('SHA256.txt',''.join(v+'  '+k+'\n'for k,v in digest.items()))
    with zipfile.ZipFile(archive)as z:
        check(z.testzip()is None and len(z.namelist())==len(files)+1,'failed ZIP')
        for obj in z.namelist():
            if obj!='SHA256.txt':check(hashlib.sha256(z.read(obj)).hexdigest()==digest[Path(obj).name],'digest')
    print(archive,archive.stat().st_size)
CAPTION="""
区域命中率与终端误差分布

图 1　固定构型与允许变构策略在目标航程–末速平面上的命中率分布。
（a）新版固定构型第 38 轮。（b）旧版变构第 17 轮。（c）按目标航程分组的平均命中率。（d）按目标末速分组的平均命中率。两组采用相同的网格划分，分别进行独立抽样。固定构型命中 17,317/65,000（26.64%），旧版变构命中 26,731/65,000（41.12%）。两组训练版本和任务样本有差异，图中比较用于描述各自的任务覆盖。

图 2　相同目标与 L2 扰动下的配对命中率对比。
（a）新版固定构型第 38 轮。（b）新版变构第 3 轮。（c）、（d）分别按目标航程和目标末速分组。两组对同一批 65,000 个任务逐例配对，命中率分别为 26.64% 和 36.01%，相差 9.37 个百分点。结果比较两套独立训练的完整策略，尚不能分离单一模块的因果贡献。

图 3　相同目标与扰动下两种策略的独有命中和净差。
（a）仅变构命中。（b）仅固定构型命中。（c）变构命中率减去固定构型命中率。（d）按目标航程分组的配对差值。两组均命中 15,311 例，均未命中 39,586 例，仅变构命中 8,097 例，仅固定构型命中 2,006 例，净增加 6,091 例。色块和曲线均以所在网格或航程组内的全部任务为分母。

图 4　终端航程与速度超差方向的空间分布。
上、下两行分别为图 1 的固定构型和允许变构策略。按实际值减目标值定义误差。从左至右依次为航程误差低于 −5 km、高于 5 km、末速误差低于 −25 m/s 和高于 25 m/s 的任务占比。只对正常完成飞行的任务判断终端误差方向，分母保留每格全部 100 例。同一任务可能同时出现航程和末速超差，四列占比不得相加。

图 5　不同目标航程和末速下的任务结局构成。
左、右两列分别为图 1 的固定构型和允许变构策略。上、下两行分别按目标航程和目标末速分组。每项任务仅归入一类。两组对应的命中、仅航程超差、仅末速超差、两项均超差、未完成任务数依次为（17,317，1,710，2,786，42,874，313）和（26,731，3,355，2,417，32,374，123）。未完成类保留发生物理约束越限等异常的任务。

图 6　不同冻结策略的经验命中率及达标网格数。
（a）新版固定构型第 38 轮。（b）旧版变构第 17 轮。（c）新版变构第 3 轮。（d）在 1% 至 100% 的各命中率阈值下，统计命中率达到或超过该阈值的网格数。以 90% 为阈值，三组分别有 61、151、107 格达标。网格阈值按观测比例计算，未作统计认证。

通用说明
目标航程为 2,075–2,400 km，目标末速为 1,175–1,800 m/s。每格宽 12.5 km、高 25 m/s，共 26 × 25 格，每格 100 例。1200 s 任务须正常结束且无物理越限，航程绝对误差不超过 5 km、末速绝对误差不超过 25 m/s。未完成和未命中任务均计入分母。
热图采用原始网格计数，无平滑或补点。黑、白等值线分别为 50% 和 90%，在网格中心之间线性插值，边缘半格沿用最近格值。它们表示特定冻结策略在给定任务分布下的经验命中水平，不能据此认定网格外的任务物理不可达。
图 1、2 每个航程组含 2,500 例，每个末速组含 2,600 例。曲线覆盖全部分组，点标记隔组显示。色带为网格分层均值的点态近似 95% 置信区间。图 3 对每个任务取变构命中指标减固定命中指标，用配对差的样本方差保留组内相关性。标准误按各网格内独立随机样本估算，分层均值方差为各格样本方差除以 100 后求和再除以格数平方。区间仅反映测试抽样波动，不含重训随机性，也未校正多重比较。极端全零或全一网格的样本方差会为零。
独立单图 A、B、C 分别对应图 6 的（a）、（b）、（c）。横排双图与图 1 的上排一致。
数据字典
grid650.csv 中 fixed38、morph17、morph03 分别对应 A、B、C。hit 是命中数，D 和 V 是分别满足航程和末速判据的正常完成数，Donly 和 Vonly 是仅航程或仅末速超差数，both 是双超差数，aborted 是未正常完成数。n_switch 为各格变构次数之和。pair_01 表示固定未命中、变构命中。其他组合按相同顺序编码。profiles51.csv 包含 26 个航程分组与 25 个末速分组。pct 表示百分数，pp 表示百分点。counts.json 记录每组总数、策略和原始结果文件校验值。
"""
if __name__=='__main__':
    horizontal()
    if '--release'in sys.argv:release()
