# v7 depth layout: art plates (skin+carrier, v6 order kept where they visibly overlap) + drive plates of the accepted mechanism.
# CP-SAT decides the order of every plate: no touching plates on one level, no pin crossing a plate between its ends,
# every bit of a drive plate hidden behind some art plate in front of it (or the seat front) in every frame.
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
from ortools.sat.python import cp_model
import itertools
from shapely import contains_xy
RT = pickle.load(open('/home/claude/drive/route7.pkl', 'rb'))['R']
POSTS = P7
def wroute(k, i): b = RT[k]['body']; return V5.wgeom(RT[k]['shape'], POSE5[b][i])
FR = list(range(0, N, 2))
# ---- plates: (name, kind, world-shape function)
PL = {}
def add(name, kind, fn, art=None): PL[name] = dict(kind=kind, fn=fn, art=art)
ARTV6 = ['legL', 'legR', 'lens', 'dress', 'head', 'collar', 'fistL', 'fistR']
for p_ in ARTV6: add(p_, 'art', (lambda p_: lambda i: wfig(p_, i))(p_), art=p_)
# nakl and braids: v5 plates = art + webs to their pivot/pin, routed in the region hidden by all art
for p_ in ('nakl', 'braidL', 'braidR'):
    add(p_, 'art', (lambda p_: lambda i: wfig(p_, i).union(wroute(p_, i)))(p_), art=p_)
PL['lens']['fn'] = lambda i: wfig('lens', i).union(wroute('lens', i))
for k in ('torsoB', 'armLB', 'fistLB', 'fistRB', 'bar', 'barF', 'car', 'rod'):
    add(k, 'mech', (lambda k: lambda i: wroute(k, i))(k))
# the main shaft carries separate plates: gear (teeth + crank pin K1), crank discs for K2 and K3, the cam
CRK = {'gear': Point(0, 0).buffer(V5.RGEAR, 96), 'crank2': Point(*KP['K2']).buffer(4.0).union(Point(0, 0).buffer(4.5)).convex_hull,
       'crank3': Point(*KP['K3']).buffer(RE3), 'cam': V5.PARTS['cam'].shape}
for k, g in CRK.items():
    add(k, 'mech', (lambda g: lambda i: V5.wgeom(g, POSE5['gear'][i]))(g))
# back panel only where it can be seen (strip between the seat line and its top edge) + pads under the leg base pins
PANELG = Polygon([(-42, SEAT(-42) - 1.5), (42, SEAT(42) - 1.5), (42, 0), (-42, 0)]).union(unary_union([Point(LEGS[l][1]).buffer(5.0) for l in ('legL', 'legR')]))
add('panel', 'fixed', lambda i: PANELG)
SH = {(k, i): PL[k]['fn'](i) for k in PL for i in FR}
SKIN = {(p_, i): tf(G6['SKIN'][p_], MM[p_][i]) for p_ in G6['SLOT'] for i in FR}
names = list(PL)
# ---- art order that the picture needs (current v6 order wherever two arts visibly overlap)
ORDER = [('braidL', 'lens'), ('braidR', 'nakl'), ('braidL', 'dress'), ('braidR', 'dress'), ('braidL', 'collar'), ('braidR', 'collar'), ('braidL', 'fistL'), ('braidR', 'fistR'), ('braidL', 'head'),
         ('legL', 'dress'), ('legR', 'dress'), ('dress', 'collar'), ('head', 'collar'), ('lens', 'collar'), ('nakl', 'collar'), ('lens', 'head'), ('nakl', 'head'),
         ('head', 'fistL'), ('head', 'fistR'), ('lens', 'fistL'), ('nakl', 'fistR'), ('nakl', 'dress'), ('lens', 'dress')]
# ---- joints
FGL, FGR = P2('fLG'), P2('fRG')
J = []
def j(name, a, b, path, r=1.0, allow=()): J.append(dict(name=name, a=a, b=b, path=path, r=r, allow=set(allow)))
j('K1', 'gear', 'bar', W5('gear', KP['K1'])); j('K2', 'crank2', 'torsoB', W5('gear', KP['K2'])); j('K3', 'crank3', 'rod', W5('gear', KP['K3']))
O5 = W5('gear', [0, 0])
for k in ('gear', 'crank2', 'crank3', 'cam'): j('shaft ' + k, 'rear', k, O5, r=1.5, allow={'bar', 'rod', 'gear', 'crank2', 'crank3', 'cam'})
j('Gd', 'bar', 'rod', W5('bar', [p5['gdx'], p5['gdy']]))
for n_, cp_ in enumerate(V5.CARPIN_BAR): j('cp%d' % n_, 'bar', 'car', W5('bar', cp_))
j('P', 'car', 'torsoB', W5('torso', Pb)); j('hQ', 'head', 'car', W5('head', P2('hQ')))
j('fG-L', 'head', 'fistLB', W5('head', FGL)); j('fG-R', 'head', 'fistRB', W5('head', FRG7))
j('aLQ', 'armLB', 'bar', W5('armL', P2('aLQ'))); j('aRQ', 'nakl', 'barF', W5('armR', P2('aRQ')))
j('elbowL', 'fistL', 'lens', W5('fistL', PIN['elL_f']), allow={'fistLB'}); j('elbowLB', 'fistLB', 'lens', W5('fistL', PIN['elL_f']), allow={'fistL'})
j('elbowR', 'fistR', 'nakl', W5('fistR', PIN['elR_f']), allow={'fistRB'}); j('elbowRB', 'fistRB', 'nakl', W5('fistR', PIN['elR_f']), allow={'fistR'})
j('braidL piv', 'head', 'braidL', W5('head', PIN['brL_h'])); j('braidR piv', 'head', 'braidR', W5('head', PIN['brR_h']))
j('braidL pin', 'braidL', 'rod', W5('braidL', P2('bLQ'))); j('braidR pin', 'braidR', 'rod', W5('braidR', P2('bRQ')))
j('head piv', 'dress', 'head', W5('torso', PIN['head_t'])); j('armL piv', 'dress', 'armLB', W5('torso', PIN['armL_t'])); j('armR piv', 'dress', 'nakl', W5('torso', PIN['armR_t']))
j('hipL', 'dress', 'legL', np.array([(MM['dress'][i] @ np.r_[G6['info']['legL'][2], 1])[:2] for i in range(N)]))
j('hipR', 'dress', 'legR', np.array([(MM['dress'][i] @ np.r_[G6['info']['legR'][2], 1])[:2] for i in range(N)]))
for s_, lg in (('L', 'legL'), ('R', 'legR')): j('base' + s_, 'panel', lg, np.repeat(np.asarray(LEGS[lg][1])[None], N, 0))
PIV = json.load(open('/home/claude/legmech/collar_geo4_2.5.json'))['torso_headN']
j('collar axle', 'dress', 'collar', np.array([(MM['dress'][i] @ np.r_[PIV['pivot'], 1])[:2] for i in range(N)]))
j('collar pin', 'head', 'collar', np.array([(MM['head'][i] @ np.r_[PIV['pin'], 1])[:2] for i in range(N)]))
for n_, pp in enumerate(POSTS['torso']): j('post torso %d' % n_, 'dress', 'torsoB', W5('torso', pp), r=1.5)
j('post lens', 'lens', 'armLB', W5('armL', POSTS['lens'][0]), r=1.5)
for n_, pp in enumerate(POSTS['barF']): j('post barF %d' % n_, 'barF', 'bar', W5('bar', pp), r=1.5)
CLR = 0.5
hits = {}
for jj in J:
    for c in names:
        if c in (jj['a'], jj['b']) or c in jj['allow']: continue
        if any(SH[(c, i)].distance(Point(jj['path'][i])) < jj['r'] + CLR for i in FR): hits[(jj['name'], c)] = 1
over = set()
for a, b in itertools.combinations(names, 2):
    if any(SH[(a, i)].intersection(SH[(b, i)]).area > 0.3 for i in FR): over.add((a, b))
# ---- visibility samples: every drive plate, and the non-art part of nakl/braids
seat = Polygon([(-80, -80), (80, -80), (80, SEAT(80)), (-80, SEAT(-80))])
VIS = []          # (plate, frozenset of art plates that cover this sample in this frame); empty set = never coverable
def samples(g, step=2.0):
    x0, y0, x1, y1 = g.bounds; xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    m = contains_xy(g, xs.ravel(), ys.ravel()); pts = np.c_[xs.ravel()[m], ys.ravel()[m]]
    return pts
ARTS = [k for k in names if PL[k]['kind'] == 'art']
nocover = {}
for k in names:
    if PL[k]['kind'] == 'fixed': continue
    for i in FR:
        g = SH[(k, i)]
        if PL[k]['kind'] == 'art': g = g.difference(SKIN[(PL[k]['art'], i)].buffer(0.3))
        if g.is_empty or g.area < 0.5: continue
        pts = samples(g)
        if not len(pts): continue
        cov = {c: contains_xy(SKIN[(PL[c]['art'], i)], pts[:, 0], pts[:, 1]) for c in ARTS if c != k}
        sm = contains_xy(seat, pts[:, 0], pts[:, 1])
        pn = contains_xy(PANELG, pts[:, 0], pts[:, 1])
        for n_ in range(len(pts)):
            if sm[n_]: continue
            S = frozenset([c for c in cov if cov[c][n_]] + (['panel'] if pn[n_] else []))
            if not S: nocover[k] = nocover.get(k, 0) + 1
            VIS.append((k, S))
VIS = list(set(VIS))
print('plates %d, joints %d, joint/plate crossings %d, touching pairs %d, visibility clauses %d' % (len(names), len(J), len(hits), len(over), len(VIS)))
print('samples visible in front of everything (cannot be hidden by any order):', nocover)
pickle.dump(dict(names=names, J=J, hits=hits, over=over, VIS=VIS, ORDER=ORDER, kinds={k: PL[k]['kind'] for k in names}), open('/home/claude/drive/layout7_data.pkl', 'wb'))
