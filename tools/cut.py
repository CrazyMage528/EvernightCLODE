import cv2, numpy as np, sys, json
INK = 22
ZERO = []
BRIGHT = 0
PHOLES = 0
F = cv2.imread('/home/claude/sh2/fused2x.png')

def region(ink, close):
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    h, w = ink.shape; ff = ink.copy(); mk = np.zeros((h+2, w+2), np.uint8)
    for (x, y) in [(0,0),(w-1,0),(0,h-1),(w-1,h-1),(w//2,0),(w//2,h-1),(0,h//2),(w-1,h//2)]:
        if ff[y, x] == 0: cv2.floodFill(ff, mk, (x, y), 2)
    m = (ff != 2).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m); k = 1+int(np.argmax(st[1:, 4]))
    return (lb == k).astype(np.uint8)

def fill_holes(m):
    ff = m.copy(); mk = np.zeros((m.shape[0]+2, m.shape[1]+2), np.uint8); cv2.floodFill(ff, mk, (0, 0), 1)
    return m | (1-ff)

def cut(name, box, dark_thr=95, close=7, big=41, pad=30, keep_holes=False):
    x0, y0, x1, y1 = box; c = F[y0-pad:y1+pad, x0-pad:x1+pad].copy()
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = cv2.medianBlur(cv2.cvtColor(c, cv2.COLOR_BGR2LAB), 51).astype(np.float32)
    paper = np.median(np.concatenate([lab[:12].reshape(-1,3), lab[-12:].reshape(-1,3), lab[:, :12].reshape(-1,3), lab[:, -12:].reshape(-1,3)]), 0)
    d = np.sqrt(((lab-paper)**2).sum(-1))
    ink = ((lab[..., 0] < dark_thr) | (d > INK)).astype(np.uint8)
    if BRIGHT:
        Lb = cv2.GaussianBlur(lab[..., 0], (0, 0), 2)
        ink |= (Lb > paper[0] + BRIGHT).astype(np.uint8)
    for zx0,zy0,zx1,zy1 in ZERO: ink[zy0:zy1,zx0:zx1]=0
    small = region(ink, close); bigr = region(ink, big)
    deep = cv2.erode(bigr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (big+10, big+10)))
    m = small | deep
    n, lb, st, _ = cv2.connectedComponentsWithStats(m); k = 1+int(np.argmax(st[1:, 4])); m = (lb == k).astype(np.uint8)
    if not keep_holes: m = fill_holes(m)
    core = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lb, st, _ = cv2.connectedComponentsWithStats(core); k = 1+int(np.argmax(st[1:, 4])); core = (lb == k).astype(np.uint8)
    r = core
    for _ in range(12): r = cv2.dilate(r, np.ones((3, 3), np.uint8)) & m
    m = cv2.morphologyEx(r, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    if PHOLES:
        dark=(cv2.GaussianBlur(lab[...,0],(0,0),1)<paper[0]-45).astype(np.uint8)
        cells=(1-dark)&m
        n2, lb2, st2, _ = cv2.connectedComponentsWithStats(cells,connectivity=4)
        for k2 in range(1, n2):
            if st2[k2, 4] < PHOLES: continue
            sel=lb2==k2
            if sel[0].any() or sel[-1].any() or sel[:,0].any() or sel[:,-1].any(): continue
            ma=np.median(lab[...,1][sel]);mb=np.median(lab[...,2][sel])
            if abs(ma-paper[1])<7 and abs(mb-paper[2])<5: m[sel]=0
    cv2.imwrite('s_%s.png' % name, np.dstack([c, m*255]))
    json.dump(dict(box=box, pad=pad), open('s_%s.json' % name, 'w'))
    v = c.copy(); e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)); v[e > 0] = (255, 0, 255)
    cv2.imwrite('s_%s_chk.jpg' % name, v)
    return m

if __name__ == '__main__':
    a = json.loads(sys.argv[1]); INK = a.get('ink', 22); ZERO = a.get('zero', []); BRIGHT = a.get('bright', 0); PHOLES = a.get('pholes', 0)
    cut(a['name'], a['box'], a.get('thr', 95), a.get('close', 7), a.get('big', 41), keep_holes=a.get('holes', False))
