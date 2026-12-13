import numpy as np, json, cv2
from PIL import Image, ImageDraw, ImageFont
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']; L = {l['id']: l for l in B['layers']}
auth = json.load(open('/home/claude/work/cad.json'))['drv']; C = json.load(open('/home/claude/work/cad_V5lc3.json'))['drv']
G = json.load(open('collar_geo4_2.5.json'))['torso_headN']; p16, q16 = np.array(G['pivot']), np.array(G['pin'])
pc = L['g_воротник']['driver_pose_at_frame']
Mt = [Dm(C['torso'][i]) @ np.linalg.inv(Dm(auth['torso'][16])) for i in range(54)]
Mh = [Dm(C['headN'][i]) @ np.linalg.inv(Dm(auth['headN'][16])) for i in range(54)]
Mc = [Dm(C['collar'][i]) @ np.linalg.inv(Dm(pc)) for i in range(54)]
q = [Mh[i] @ np.r_[q16, 1] for i in range(54)]
sd = np.array([(np.linalg.inv(Mt[i]) @ q[i])[:2] for i in range(54)]); sc = np.array([(np.linalg.inv(Mc[i]) @ q[i])[:2] for i in range(54)])
geo = dict(pivot_on_torso_pose16=[round(v, 2) for v in p16], pin_on_head_carrier_pose16=[round(v, 2) for v in q16],
           dress_slot_len=round(float(np.ptp(sd, 0).max()), 1), collar_slot_len=round(float(np.ptp(sc, 0).max()), 1),
           collar_rot_range=[round(min(c[2] for c in C['collar']) - C['collar'][16][2], 1), round(max(c[2] for c in C['collar']) - C['collar'][16][2], 1)])
print(geo); json.dump(dict(geo, dress_slot_path=np.round(sd, 2).tolist(), collar_slot_path=np.round(sc, 2).tolist()), open('collar_mount.json', 'w'), indent=1)
V = '/home/claude/legmech/lay_band/'
x0, x1, y0, y1 = -22, 30, 18, 72; S = 16                              # world window, px/mm
W, H = (x1 - x0) * S, (y1 - y0) * S
def crop(f, fade):
    im = cv2.imread(V + f, -1); c0, c1 = int((x0 - xmin) * 25), int((x1 - xmin) * 25); r0, r1 = int((ymax - y1) * 25), int((ymax - y0) * 25)
    im = cv2.resize(im[r0:r1, c0:c1], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32); im[..., 3] *= fade; return im
bg = np.full((H, W, 3), 255, np.float32)
for f, fade in (('05_p_платье_wb.png', .35), ('08_g_воротник.png', .55), ('09_g_голова.png', .18)):
    im = crop(f, fade); a = im[..., 3:4] / 255; bg = im[..., :3] * a + bg * (1 - a)
img = Image.new('RGB', (W, H + 135), 'white'); img.paste(Image.fromarray(cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_BGR2RGB)), (0, 0)); d = ImageDraw.Draw(img)
P = lambda w: ((w[0] - x0) * S, (y1 - w[1]) * S)
d.line([P(w) for w in sd], fill=(30, 110, 220), width=7, joint='curve'); d.line([P(w) for w in sc], fill=(230, 120, 0), width=7, joint='curve')
for w, col in ((p16, (200, 0, 0)), (q16, (0, 0, 0))):
    x, y = P(w); d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=col, width=4)
fb = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 22); f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 19)
d.text((14, 10), 'Крепление воротника (поза 16, вид спереди)', font=fb, fill=(0, 0, 0))
lines = [((200, 0, 0), 'ось: штифт корпуса (платья) в отверстии воротника  (%.1f; %.1f) мм' % tuple(p16)),
         ((0, 0, 0), 'палец от держателя головы  (%.1f; %.1f) мм' % tuple(q16)),
         ((30, 110, 220), 'паз в платье под палец, %.1f мм — всегда закрыт воротником' % geo['dress_slot_len']),
         ((230, 120, 0), 'глухой паз с тыльной стороны воротника, %.1f мм' % geo['collar_slot_len'])]
for k, (c, t) in enumerate(lines): d.text((14, H + 8 + 30 * k), t, font=f, fill=c)
img.save('/tmp/схема_крепления_воротника.png')
