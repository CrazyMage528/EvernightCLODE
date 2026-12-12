# v2 layers -> neck under the collar:
#  head_nostub.png : v2 head with the neck stub cut off under the chin (chin outline redrawn there)
#  col_B.png       : v2 collar with the light band above the V lines removed (collar top = the V line)
#  neck_canvas.png : a neck that belongs to the collar part (moves with it), drawn under the collar and the face
import cv2, numpy as np
H = cv2.imread('head.png', cv2.IMREAD_UNCHANGED); C = cv2.imread('col.png', cv2.IMREAD_UNCHANGED)
LINE = np.array([2, 2, 60], np.uint8)                       # outline colour of the head art (BGR)

# --- 1. head: cut the stub at the face's lower edge and run a thin chin line across where it faded out
b = lambda x: 1983.0 + (x - 1725) * 4.0 / 240                # face bottom edge between the two chin-line wedges
LW = 6.0
Hn = H.copy()
for x in range(1722, 1979):
    bb = b(x)
    for y in range(int(bb - LW) - 2, int(bb) + 3):
        yc_ = y + 0.5
        keep = np.clip(bb - yc_ + 0.5, 0, 1)                  # antialiased cut
        if keep <= 0: Hn[y, x, 3] = 0; continue
        line = np.clip(yc_ - (bb - LW) + 0.5, 0, 1) * keep  # line coverage inside the kept part
        a0 = H[y, x, 3] / 255.
        a = keep * max(a0, line)
        rgb = LINE * line + H[y, x, :3] * (1 - line)
        Hn[y, x, :3] = np.clip(rgb, 0, 255); Hn[y, x, 3] = int(round(a * 255))
    Hn[int(bb) + 3:2200, x, 3] = 0
cv2.imwrite('head_nostub.png', Hn)

# --- 2. collar: remove light band pixels above the first dark/red pixel of each column (V line, brooch, lapel)
Cb = C.copy()
for x in range(1550, 2060):
    for y in range(1920, 2080):
        p = C[y, x].astype(int)
        if p[3] < 40: continue
        dark = p[:3].sum() < 330 or p[2] > p[1] + 60
        if dark: break
        Cb[y, x, 3] = 0
cv2.imwrite('col_B.png', Cb)

# --- 3. neck: column from under the face to under the collar, skin with a shadow under the chin
NX0, NX1, NY0, NY1 = 1600, 2020, 1800, 2140
Wc, Hc = C.shape[1], C.shape[0]
S = 4                                                       # supersample for a smooth outline
mask = np.zeros(((NY1 - NY0 + 40) * S, (NX1 - NX0 + 40) * S), np.uint8)
ox, oy = NX0 - 20, NY0 - 20
poly = np.array([(NX0 + 6, NY0), (NX1 - 6, NY0), (NX1, NY1), (NX0, NY1)], float)   # slightly wider at the base
cv2.fillPoly(mask, [((poly - (ox, oy)) * S).astype(np.int32)], 255, cv2.LINE_AA)
edge = np.zeros_like(mask)
for a, b in ((poly[0], poly[3]), (poly[1], poly[2])):       # outlines on the two sides only
    cv2.line(edge, tuple(((a - (ox, oy)) * S).astype(int)), tuple(((b - (ox, oy)) * S).astype(int)), 255, 7 * S, cv2.LINE_AA)
edge = cv2.bitwise_and(edge, mask)
mask = cv2.resize(mask, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
edge = cv2.resize(edge, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
h, w = mask.shape
yy = np.arange(h)[:, None] + oy
sh = np.array([158, 146, 220], np.float32); base = np.array([178, 168, 234], np.float32)   # shadow under the chin -> v2 stub colour
t = np.clip((yy - 1990) / 55.0, 0, 1)[..., None]
fill = sh * (1 - t) + base * t
fill = np.broadcast_to(fill, (h, w, 3))
rgb = fill * (1 - edge[..., None]) + LINE.astype(np.float32) * edge[..., None]
N = np.zeros_like(C)
N[oy:oy + h, ox:ox + w, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
N[oy:oy + h, ox:ox + w, 3] = (mask * 255 + .5).astype(np.uint8)
cv2.imwrite('neck_canvas.png', N)
print('done')
