# v7 = v6 magnetic figure + the accepted drive (mech v5) behind it.
# Common world frame: x right, y up, mm (= v6 world and v5sim world; motions identical, checked 0.000 mm).
import sys, os, json, pickle
sys.path.insert(0, '/home/claude/mech'); sys.path.insert(0, '/home/claude/fig')
import numpy as np
import v5parts as V5
from shapely.geometry import Point, LineString, Polygon, box
from shapely.ops import unary_union
from shapely import affinity
from motion import motions, Dm, SEAT
N = 54
M5 = V5.M; p5 = V5.p; PIN = V5.PIN; P2 = V5.P2; POSE5 = V5.POSE
G6 = pickle.load(open('/home/claude/fig/out6/geo6.pkl', 'rb'))
X = json.load(open('/home/claude/legmech/legfit2_x.json'))
LEGS = {'legL': (np.array(X['legLg'][:2]), np.array(X['legLg'][2:4])), 'legR': (np.array(X['legR'][:2]), np.array(X['legR'][2:4]))}
MM = motions(LEGS)                                     # v6 part motions (pose16 world -> frame world)
tf = lambda g, m: affinity.affine_transform(g, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 2], m[1, 2]])
FIG = list(G6['SLOT'])                                 # 11 figure parts (carrier + skin)
LEVEL_FIG = {p: float(G6['SLOT'][p]) for p in FIG}
BODY5 = {'dress': 'torso', 'head': 'head', 'lens': 'armL', 'nakl': 'armR', 'fistL': 'fistL', 'fistR': 'fistR', 'braidL': 'braidL', 'braidR': 'braidR'}
def W5(body, pt): return V5.W(body, pt)                # world path of a body-fixed point (v5 frames)
def wshape5(k, i): return V5.wgeom(V5.PARTS[k].shape, POSE5[V5.PARTS[k].body][i])
def wfig(p, i): return tf(G6['SKIN'][p].union(G6['CARF'][p]), MM[p][i])
SEATZ = Polygon([(-80, -80), (80, -80), (80, SEAT(80)), (-80, SEAT(-80))])
PANEL = box(-42, -62, 42, 0)
def cover(i):                                         # everything in front that hides a back part, frame i
    return unary_union([tf(G6['SKIN'][p], MM[p][i]) for p in FIG] + [SEATZ, PANEL])
# ---- v7 changes to the drive plates (shared by all scripts)
P7 = json.load(open('/home/claude/drive/posts7.json'))
KP = V5.KP; Pb = np.array([p5['Pbx'], p5['Pby']])
_tb = V5.Part('torsoB', 'torso', 'mech').hole('P', Pb).groove('K2', V5.path_in('torso', 'gear', KP['K2']))
for _n, _pp in enumerate(P7['torso']): _tb.hole('post%d' % _n, _pp)
V5.PARTS['torsoB'] = _tb
V5.PARTS['bar'].grooves = [g for g in V5.PARTS['bar'].grooves if g[0] != 'aRQ']        # right-arm groove moves to the bar front plate
V5.PARTS['rod'].holes = [(h[0], h[1], h[2], 2.6) if h[0] == 'K3' else h for h in V5.PARTS['rod'].holes]   # slimmer ring: the main shaft passes beside it
_bf = V5.Part('barF', 'bar', 'mech').groove('aRQ', V5.path_in('bar', 'armR', P2('aRQ')))
for _n, _pp in enumerate(P7['barF']): _bf.hole('post%d' % _n, _pp)
V5.PARTS['barF'] = _bf
for _k in ('torsoB', 'barF', 'bar', 'rod'): V5.PARTS[_k].shape = V5.PARTS[_k].solid()
# right fist lever: its own head pin (chosen so the lever between dress and head stays hidden and clear of other pins)
FRG7 = np.array(P7['fRG'])
_fr = V5.Part('fistRB', 'fistR', 'mech').hole('ax', PIN['elR_f'], r=V5.PIN_R).groove('fG', V5.path_in('fistR', 'head', FRG7))
_fr.shape = _fr.solid(); V5.PARTS['fistRB'] = _fr
# braid rod on an eccentric (strap around a disc on the shaft) instead of a crank pin: the shaft then runs inside the rod's ring
RE3 = float(np.linalg.norm(KP['K3'])) + 1.5 + 2.2          # eccentric disc radius (covers the shaft d3 with 2.2 mm wall)
V5.PARTS['rod'].holes = [(h[0], h[1], RE3 + 0.2, 2.6) if h[0] == 'K3' else h for h in V5.PARTS['rod'].holes]
V5.PARTS['rod'].shape = V5.PARTS['rod'].solid()
