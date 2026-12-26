"""Open-ended, fit-only discovery on an integer lattice. No coordinate clipping."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import nextafter
import random
import re
from . import contract as t, space, curriculum_design as old, coverage_design as reference
from .contract import c,ca,check,digest

CENTER, ORIGIN = old.CENTER, 11
STEP, ANCHOR = (12.5,25.), (2187.5,1325.)
BATCH, REPEATS, WIDTH, BLOCKS = 25,4,12,10
ROUNDS = BLOCKS*REPEATS
FIT,HOLD,PER_TILE = 320,32,12
SEED=20261224584
OFFSET=dict(fit=58100000,hold=58200000,admit=58300000,fresh=58400000,extension=58500000)
PRIOR=dict.fromkeys(CENTER,480)
CENTER_TILES=tuple(f'x{i}y{j}' for i in range(3,7) for j in range(3,7))
DIRECTIONS=('short','long','slow','fast','short_fast','long_fast','short_slow','long_slow')
MIN_ADMIT=12
REGISTRY_LIMIT=2000
MAX_EVAL=2400+WIDTH*BLOCKS*PER_TILE
def admit_n(r):
    return max(192,MIN_ADMIT*(4+WIDTH*((r-1)//REPEATS+1)))
MAX_FLIGHTS=ROUNDS*2*(FIT+HOLD)+(ROUNDS-1)*FIT+sum(2*admit_n(r) for r in range(1,ROUNDS+1))+MAX_EVAL

def indices(tile):
    m=re.fullmatch(r'x(-?\d+)y(-?\d+)',tile)
    check(m is not None,'invalid grid index')
    a,b=map(int,m.groups())
    check(tile==f'x{a}y{b}','noncanonical signed tile')
    return a,b

def bounds(tile):
    i,j=indices(tile)
    x=ANCHOR[0]+i*STEP[0]
    y=ANCHOR[1]+j*STEP[1]
    return [x,x+STEP[0],y,y+STEP[1]]

def direction(tile):
    i,j=indices(tile)
    a='short' if i<3 else 'long' if i>6 else ''
    b='slow' if j<3 else 'fast' if j>6 else ''
    return '_'.join(x for x in (a,b) if x) or 'center'

def cell(tile):
    if tile not in CENTER_TILES:
        indices(tile)
        return tile
    i,j=indices(tile)
    return f'r0{int(i>=5)}v0{int(j>=5)}'

def _depth(tile):
    i,j=indices(tile)
    return max(3-i,i-6,3-j,j-6,0)

def neighbors(key):
    """Only shared edges count, including when a block closes a corner."""
    i,j=indices(key)
    return {f'x{i-1}y{j}',f'x{i+1}y{j}',f'x{i}y{j-1}',f'x{i}y{j+1}'}

@lru_cache(maxsize=64)
def _choices(known):
    """Complete inner squares and center a contiguous strip on each outer side."""
    target=len(known)+WIDTH
    lo,hi=3,6
    while (hi-lo+1)**2<target:
        lo-=1
        hi+=1
    inner={f'x{i}y{j}' for i in range(lo+1,hi) for j in range(lo+1,hi)}
    length=(target-len(inner))//4
    remaining=(hi-lo+1)**2-target
    # On closing a shell each strip owns one corner. Until then leave corners
    # for last, but reach an endpoint before the next block must fill them.
    starts=(lo,) if not remaining else range(lo+1,hi-length+1)
    choices=[]
    for start in starts:
        end=start+length-1
        if 0<remaining<=WIDTH and start!=lo+1 and end!=hi-1:
            continue
        shape=inner.copy()
        for i in range(start,end+1):
            # Quarter turns around (4.5,4.5) keep the four sides balanced.
            j=lo+hi-i
            shape.update((f'x{i}y{lo}',f'x{hi}y{i}',f'x{j}y{hi}',f'x{lo}y{j}'))
        fresh=shape-known
        if len(fresh)==WIDTH and all(neighbors(k)&known for k in fresh):
            offset=abs(start+end-lo-hi)
            choices.append((offset,tuple(sorted(fresh,key=lambda k:(_depth(k),k)))))
    check(bool(choices),'no edge-connected compact frontier')
    best=min(offset for offset,_ in choices)
    return tuple(tiles for offset,tiles in choices if offset==best)

def _pick(known,block,stats):
    def uncertainty(tile):
        # Only the retained actor's cumulative fit counts at the block boundary.
        adjacent=(stats[cell(k)] for k in neighbors(tile)&known)
        best=max(Fraction(m['hits'],m['n']) for m in adjacent)
        return abs(best-Fraction(7,10))  # Preserve ties on opposite sides of 70%.
    def rank(tiles):
        score=sum(uncertainty(k) for k in tiles) if block else 0
        return score,digest([SEED,block,tiles])
    return min(_choices(known),key=rank)

SEED_TILES=_pick(frozenset(CENTER_TILES),0,None)

class AreaRule(dict):
    """Serialize a fixed weighting rule, not a mutable list of currently visited tiles."""
    def __missing__(self,k):
        check(cell(k)==k,'unexpected subcell in historical fit')
        return self['noncentral_tile']
    def get(self,k,default=None):
        return self[k]

AREA=AreaRule(dict.fromkeys(CENTER,4),noncentral_tile=1)
SPEC=ca.json_value(dict(schema='adaptive17/open100/2',seed=17,coordinate_seed=SEED,workers=t.WORKERS,
    start_generation=ORIGIN,rounds=ROUNDS,block_size=REPEATS,tiles_per_block=WIDTH,
    batch=BATCH,attempts_per_new_tile=BATCH*REPEATS,first=SEED_TILES,fields=OFFSET,step=STEP,anchor=ANCHOR,
    fit=FIT,hold=HOLD,prior_fit=PRIOR,weight_rule=AREA,admit_per_cell=MIN_ADMIT,
    gate=dict(t.SPEC['gate'],quota='12 fresh pairs per center stratum and every opened tile'),
    directions=DIRECTIONS,max_new_flights=MAX_FLIGHTS,
    allocation='25 per fresh tile + 5 per historical center stratum; four batches, including every failure',
    sampling='uniform independently within each tile, disjoint target and L2 fields across roles',
    expansion='nearest Chebyshev shell first, each new tile shares an edge with a pre-block tile',
    shape='quarter-turn symmetry, contiguous side strips as centered as possible, corners last with edge support',
    selection='minimize summed absolute distance of best adjacent retained fit hit rate from 70% among equal shapes',
    tie_break='digest of coordinate seed, completed block count and ordered tiles, including the first block',
    mastery='retained actor, >=90% on fresh n>=10, no physical/early failure; not a prerequisite for exploration',
    evaluation='historical 1200 descriptive + fresh 1200 reference + 12 per new outside tile after freeze; separate',
    test_access=False))

def depths():
    return dict(block=1,current=list(SEED_TILES),past=[])

def active(d):
    return list(CENTER)+d['past']+d['current']

def validate(d,r,prior):
    check(type(r) is int and 1<=r<=ROUNDS and d['block']==(r-1)//REPEATS+1,'invalid block')
    all_tiles=d['past']+d['current']
    check(len(d['current'])==WIDTH and len(all_tiles)==len(set(all_tiles))==d['block']*WIDTH
          and all(cell(k)==k for k in all_tiles) and all_tiles[:WIDTH]==list(SEED_TILES),'changed frontier')
    known=frozenset(CENTER_TILES)
    for start in range(0,len(all_tiles),WIDTH):
        batch=tuple(all_tiles[start:start+WIDTH])
        check(batch in _choices(known),'invalid compact expansion')
        known=known.union(batch)
    expected={k:PRIOR[k]+(r-1)*5 for k in CENTER}
    expected.update(dict.fromkeys(d['past'],REPEATS*BATCH))
    if (r-1)%REPEATS:
        expected.update(dict.fromkeys(d['current'],((r-1)%REPEATS)*BATCH))
    check(prior==expected and sum(expected.values())==sum(PRIOR.values())+(r-1)*FIT,'fit inventory drift')

def frontier(d,stats):
    known=frozenset(CENTER_TILES+d_as_tuple(d))
    picks=_pick(known,d['block'],stats)
    return dict(block=d['block']+1,current=list(picks),past=list(d_as_tuple(d)))

def d_as_tuple(d):
    return tuple(d['past']+d['current'])

def allocate(d,r,split,prior):
    validate(d,r,prior)
    check(split in ('fit','hold','admit'),'bad split')
    if split=='admit':
        counts=dict.fromkeys(active(d),MIN_ADMIT)
        check(sum(counts.values())==admit_n(r)<REGISTRY_LIMIT,'admission budget')
    else:
        counts=dict.fromkeys(CENTER,5 if split=='fit' else 2)
        counts.update(dict.fromkeys(d['current'],BATCH if split=='fit' else 2))
        check(sum(counts.values())==(FIT if split=='fit' else HOLD),'fit/hold budget')
    return counts

def _draw(draws,r,split,offset,groups=None,counts=None,panel=None):
    check(len(draws)<REGISTRY_LIMIT,'scenario stride')
    rng=random.Random(SEED+offset)
    rng.shuffle(draws)
    result=[]
    for j,tile in enumerate(draws):
        k=cell(tile)
        a,b,u,v=bounds(tile)
        x=min(a+(b-a)*rng.random(),nextafter(b,a))
        y=min(u+(v-u)*rng.random(),nextafter(v,u))
        seed=offset+j
        name=f'cv17_{split}_{seed}_0'
        target=dict(name=name,range_km=x,speed_mps=y)
        case=dict(case_id=name,target_id=name,scenario_id=f'L2_{seed}',scenario=c.asdict(
            c.scenario('L2',seed,c.CFG)),slot=0,split=split,stream=17,target=target)
        row=dict(cell=k,tile=tile,direction=direction(tile),depth=_depth(tile),
            generation=ORIGIN+r if r else 0,curriculum_round=r,case=case,
            range_km=x,speed_mps=y,split=split)
        if groups is not None:
            row.update(admission_group=groups[k],protected_quota=counts[k] if groups[k] in space.PROTECTED_GROUPS else 0)
        if panel:
            row['panel']=panel
        result.append(row)
    return ca.json_value(result)

def sample(d,r,split,groups=None,*,prior=None):
    check(space.CENTER_ONLY,'requires selected center')
    counts=allocate(d,r,split,prior)
    check((split=='admit' and groups is not None and set(groups)==set(counts)) or
          (split!='admit' and groups is None),'bad admission strata')
    offset=OFFSET[split]+r*REGISTRY_LIMIT
    rows=[]
    for k,n in sorted(counts.items()):
        bucket=[v for v in CENTER_TILES if cell(v)==k] if k in CENTER else [k]
        # Rotate the nondivisible center quota instead of always favoring one subtile.
        rows.extend(bucket[(i+r-1)%len(bucket)] for i in range(n))
    return _draw(rows,r,split,offset,groups,counts)

def valid_fit(p):
    tile=p['tile'];a,b,u,v=bounds(tile)
    return (cell(tile)==p['cell'] and a<=p['range_km']<b and u<=p['speed_mps']<v and
            p['case']['target']['range_km']==p['range_km'] and p['case']['target']['speed_mps']==p['speed_mps'])

def observe(d,r,fit,roles,history,model):
    prior=history[-1]['fit_totals'] if history else PRIOR
    check(len(history)==r-1 and d==(history[-1]['next_depths'] if history else depths())
          and fit==sample(d,r,'fit',prior=prior),'invalid fit manifest')
    snap=old.fit_snapshot(d,r,fit,roles,history,model,list(CENTER)+d['current'])
    for k in d['past']:
        snap['groups'][k]=('historical_mastered' if k in snap['protected'] else
                           'existing' if k in snap['witnessed'] else 'unwitnessed')
    counts=Counter(prior)
    counts.update(p['cell'] for p in fit)
    summary={k:dict(v) for k,v in (history[-1]['discovery'] if history else {}).items()}
    for k,m in snap['fit_metrics'].items():
        q=summary.setdefault(k,dict(n=0,hits=0))
        q['n']+=m['n'];q['hits']+=m['hits']
    nxt=frontier(d,summary) if r%REPEATS==0 and r<ROUNDS else d
    if r<ROUNDS:
        validate(nxt,r+1,dict(counts))
    else:
        check(all(counts[k]==BATCH*REPEATS for k in d_as_tuple(d)),'unfilled last block')
    return dict(snap,next_depths=nxt,fit_totals=dict(counts),discovery=summary)

def admission(snapshot,r,points,*,prior):
    check(points==sample(snapshot['depths'],r,'admit',snapshot['groups'],prior=prior),'admission plan changed')
    return old.assignment(snapshot,r,points)

def panels():
    base=reference.sample(reference.depths(reference.LIMIT),0,'evaluation')
    hist=[dict(p,panel='historical',cell=cell(p['tile'])) for p in base]
    fresh=_draw(sorted(reference.TILES)*PER_TILE,0,'evaluation',OFFSET['fresh'],panel='fresh')
    return hist+fresh

def extension(d):
    tiles=sorted(set(d_as_tuple(d))-set(reference.TILES))
    return _draw(tiles*PER_TILE,0,'evaluation',OFFSET['extension'],panel='extension')
