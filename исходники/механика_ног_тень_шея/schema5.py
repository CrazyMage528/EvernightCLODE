import numpy as np, json, cv2
from PIL import Image, ImageDraw, ImageFont
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']; L = {l['id']: l for l in B['layers']}
auth = json.load(open('/home/claude/work/cad.json'))['drv']; C = json.load(open('/home/claude/work/cad_V7.json'))['drv']
G = json.load(open('collar_geo4_2.5.json'))['torso_headN']; p16, q16 = np.array(G['pivot']), np.array(G['pin'])
pc = L['g_воротник']['driver_pose_at_frame']
Mc = [Dm(C['collar'][i]) @ np.linalg.inv(Dm(pc)) for i in range(54)]
Mh = [Dm(C['headN'][i]) @ np.linalg.inv(Dm(auth['headN'][16])) for i in range(54)]
sc = np.array([(np.linalg.inv(Mc[i]) @ Mh[i] @ np.r_[q16, 1])[:2] for i in range(54)])          # pin path in the collar plate
V = '/home/claude/legmech/lay_v9/'
x0, x1, y0, y1 = -24, 32, 28, 80; S = 15; W, H = (x1 - x0) * S, (y1 - y0) * S
def crop(f):
    im = cv2.imread(V + f, -1); c0, c1 = int((x0 - xmin) * 25), int((x1 - xmin) * 25); r0, r1 = int((ymax - y1) * 25), int((ymax - y0) * 25)
    return cv2.resize(im[r0:r1, c0:c1], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
bg = np.full((H, W, 3), 255, np.float32)
for f, fade in (('05_p_платье_wb.png', .25), ('09_g_голова.png', .55), ('08_g_воротник.png', .45)):
    im = crop(f); a = im[..., 3:4] / 255 * fade; bg = im[..., :3] * a + bg * (1 - a)
img = Image.new('RGB', (W, H + 230), 'white'); img.paste(Image.fromarray(cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_BGR2RGB)), (0, 0)); d = ImageDraw.Draw(img)
hm = (crop('09_g_голова.png')[..., 3] > 128).astype(np.uint8)
cs, _ = cv2.findContours(hm, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
for c in cs:
    pts = [tuple(p[0]) for p in c[::3]]
    for k in range(0, len(pts) - 1, 2): d.line([pts[k], pts[k + 1]], fill=(0, 90, 200), width=3)
P = lambda w: ((w[0] - x0) * S, (y1 - w[1]) * S)
d.line([P(w) for w in sc], fill=(230, 120, 0), width=8)
for w, col in ((p16, (200, 0, 0)), (q16, (0, 0, 0))):
    x, y = P(w); d.ellipse([x - 11, y - 11, x + 11, y + 11], outline=col, width=4)
fb = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22); f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 17)
d.text((12, 8), 'Голова с шеей и воротник v5 (поза 16, вид спереди, мм)', font=fb, fill=(0, 0, 0))
lines = [((0, 90, 200), 'синий пунктир: контур пластины голова + шея (нижняя часть\nвсегда закрыта воротником, на ней рисовать не нужно)'),
         ((200, 0, 0), 'ось воротника: штифт корпуса в отверстии воротника (%.1f; %.1f);\nв пластине головы вокруг него сквозной вырез (голова ходит, штифт стоит)' % tuple(p16)),
         ((0, 0, 0), 'палец на пластине головы (%.1f; %.1f), входит в воротник сзади' % tuple(q16)),
         ((230, 120, 0), 'глухой паз с тыльной стороны воротника, %.1f мм;\nпаз в платье больше не нужен' % float(np.ptp(sc, 0).max()))]
yy = H + 8
for c, t in lines: d.multiline_text((12, yy), t, font=f, fill=c, spacing=4); yy += 26 * (t.count('\n') + 1) + 10
img.save('/tmp/схема_голова_шея_воротник_v5.png'); print(img.size)
