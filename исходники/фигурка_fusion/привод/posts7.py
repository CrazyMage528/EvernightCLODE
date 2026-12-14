# Where can a rigid post join a figure carrier to its drive plate behind? It must stay clear of every plate in the slots it crosses.
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
from shapely import contains_xy
RP, CLR = 1.5, 1.2                       # post d3, clearance
def body_pose5(b, i): return POSE5[b][i]
def to_body(b, i, g):                    # world geometry -> v5 body frame
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
def free_region(part, body, cross):
    """points (body frame) inside the part's carrier-allowed region whose world path avoids all 'cross' plates"""
    allow = None
    for i in range(N):
        a = to_body(body, i, tf(G6['SKIN'][part], MM[part][i]).buffer(-(RP + 1.0)))
        allow = a if allow is None else allow.intersection(a)
    bad = None
    for i in range(0, N):
        g = unary_union([wfig(c, i) for c in cross]).buffer(RP + CLR)
        b_ = to_body(body, i, g); bad = b_ if bad is None else bad.union(b_)
    return allow.difference(bad), allow
OUTR = {}
for part, body, cross in (('dress', 'torso', ['legL', 'legR', 'lens', 'nakl', 'braidL', 'braidR']),
                          ('lens', 'armL', ['braidL', 'braidR']), ('nakl', 'armR', ['braidL', 'braidR'])):
    fr, al = free_region(part, body, cross)
    OUTR[part] = fr
    print('%-6s post area free %.0f of %.0f mm2' % (part, fr.area, al.area))
pickle.dump(OUTR, open('/home/claude/drive/postfree.pkl', 'wb'))
