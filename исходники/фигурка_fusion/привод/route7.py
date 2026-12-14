# Re-route the drive plates inside the region the v6 figure always hides (v5route method, v6 cover).
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
from shapely import contains_xy
from skimage.graph import route_through_array
from scipy.sparse.csgraph import minimum_spanning_tree
KP = V5.KP; Pb = np.array([p5['Pbx'], p5['Pby']])
POSTS = json.load(open('/home/claude/mech/v5posts.json'))
tb = V5.Part('torsoB', 'torso', 'mech').hole('P', Pb).groove('K2', V5.path_in('torso', 'gear', KP['K2']))
for n_, pp in enumerate(POSTS['torso']): tb.hole('post%d' % n_, pp)
V5.PARTS['torsoB'] = tb
CV = [cover(i) for i in range(N)]
def to_body(b, i, g):
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
HB = {}
def hidden(b):
    if b not in HB:
        g = None
        for i in range(N):
            h = to_body(b, i, CV[i]); g = h if g is None else g.intersection(h)
        HB[b] = g.buffer(0)
    return HB[b]
STEP, WEB = 0.5, V5.BARW / 2
def route(k):
    pt = V5.PARTS[k]; H = hidden(pt.body)
    nodes = [h[1] for h in pt.holes] + [q_[1] for q_ in pt.pins] + [g_[1][len(g_[1]) // 2] for g_ in pt.grooves]
    for e in pt.extra: nodes.append(np.array(e.representative_point().coords[0]))
    if k in ('nakl', 'braidL', 'braidR', 'lens'):
        art = to_body(pt.body, 16, tf(G6['SKIN'][k], MM[k][16])); nodes.append(np.array(art.buffer(-2).representative_point().coords[0]))
    else: art = None
    Pm = np.array(nodes); x0, y0 = Pm.min(0) - 40; x1, y1 = Pm.max(0) + 40
    xs = np.arange(x0, x1, STEP); ys = np.arange(y0, y1, STEP); gx, gy = np.meshgrid(xs, ys)
    F = contains_xy(H.buffer(-(WEB + 0.3)), gx.ravel(), gy.ravel()).reshape(gx.shape)
    cost = np.where(F, 1.0, 400.0)
    toij = lambda q: (int(np.clip(round((q[1] - y0) / STEP), 0, F.shape[0] - 1)), int(np.clip(round((q[0] - x0) / STEP), 0, F.shape[1] - 1)))
    n = len(Pm); C = np.zeros((n, n)); PATHS = {}
    for a in range(n):
        for b in range(a + 1, n):
            path, c = route_through_array(cost, toij(Pm[a]), toij(Pm[b]), fully_connected=True, geometric=True); C[a, b] = C[b, a] = c; PATHS[(a, b)] = path
    mst = minimum_spanning_tree(C).toarray(); lines = []; bad = 0
    for a, b in zip(*np.nonzero(mst)):
        a, b = min(a, b), max(a, b); path = PATHS[(a, b)]
        q = np.array([(x0 + jj * STEP, y0 + ii * STEP) for ii, jj in path]); q[0] = Pm[a]; q[-1] = Pm[b]
        bad += sum(not F[ii, jj] for ii, jj in path) * STEP
        lines.append(np.array(LineString(q).simplify(0.5).coords))
    pt.web = False; pt.webs = [LineString(l_).buffer(WEB, 16) for l_ in lines]
    shape = pt.solid()
    keep = unary_union([Point(*h[1]).buffer(h[2] + 1.2, 24) for h in pt.holes] + [Point(*q_[1]).buffer(V5.PIN_R + 1.2, 24) for q_ in pt.pins] + [LineString(g_[1]).buffer(g_[2] / 2 + 1.2, 16) for g_ in pt.grooves])
    clip = H.buffer(-0.3).union(keep)
    if art is not None: clip = clip.union(art)
    shape = shape.intersection(clip).buffer(0)
    if art is not None: shape = shape.difference(art.buffer(-0.01)).buffer(0)   # keep only what reaches beyond the art (the art itself is the v6 plate)
    feats = unary_union([Point(*h[1]).buffer(max(h[3], h[2] + 0.8), 24) for h in pt.holes] + [Point(*q_[1]).buffer(q_[2], 24) for q_ in pt.pins] + [LineString(g_[1]).buffer(g_[2] / 2 + V5.WALL, 16) for g_ in pt.grooves])
    out_ = feats.difference(H).area if not feats.is_empty else 0
    return dict(shape=shape, body=pt.body, lines=lines, bad=bad, feat_out=out_)
R = {}
for k in ('torsoB', 'armLB', 'fistLB', 'fistRB', 'bar', 'car', 'rod', 'nakl', 'braidL', 'braidR', 'lens'):
    R[k] = route(k)
    print('%-7s webs %d | web outside hidden %.1f mm | features outside hidden %.1f mm2 | area %.0f' % (k, len(R[k]['lines']), R[k]['bad'], R[k]['feat_out'], R[k]['shape'].area), flush=True)
pickle.dump({'R': R, 'HB': HB}, open('/home/claude/drive/route7.pkl', 'wb'))
