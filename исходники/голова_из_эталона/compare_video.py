import sys, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
REF = '/home/claude/ref2/fr/r%03d.png'      # author's CAD video, 54 frames per cycle; our frame i == ref frame 108+i
cols = [(None, 'эталон: CAD автора', 'точная камера, без подгонки'),
        ('/home/claude/work/frHR5', 'было', 'голова ниже и мельче эталона'),
        ('/home/claude/work/frHR8', 'стало', 'голова на месте, пряди как в эталоне')]
FB = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 20)
FS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
def ours(d, i):
    f = cv2.imread(f'{d}/f%02d.png' % i, cv2.IMREAD_UNCHANGED); a = f[..., 3:4] / 255.
    return (f[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
A = np.vstack([np.load('/home/claude/face/render2ref.npy'), [0, 0, 1]]); Ai = np.linalg.inv(A)[:2]
def ref(i): return cv2.warpAffine(cv2.imread(REF % (108 + i + 1)), Ai, (760, 960), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
PW = 440; N = len(cols); y0, y1, x0c, x1c = 140, 460, 185, 560; ZH = int(PW * (y1 - y0) / (x1c - x0c))
for i in range(54):
    can = np.full((52 + 556 + ZH, PW * N, 3), 255, np.uint8)
    for k, (d, t, st) in enumerate(cols):
        f = ref(i) if d is None else ours(d, i); x0 = PW * k
        can[52:608, x0:x0 + PW] = cv2.resize(f, (PW, 556), interpolation=cv2.INTER_AREA)
        can[608:608 + ZH, x0:x0 + PW] = cv2.resize(f[y0:y1, x0c:x1c], (PW, ZH), interpolation=cv2.INTER_CUBIC)
    can[607:609, :] = (160, 160, 160)
    for k in range(1, N): can[:, PW * k - 1:PW * k + 1] = (200, 200, 200)
    im = Image.fromarray(can[..., ::-1]); dr = ImageDraw.Draw(im)
    for k, (d, t, st) in enumerate(cols):
        dr.text((PW * k + 12, 6), t, font=FB, fill=(0, 0, 0)); dr.text((PW * k + 12, 34), st, font=FS, fill=(90, 90, 90))
    im.save('c%02d.png' % i)
