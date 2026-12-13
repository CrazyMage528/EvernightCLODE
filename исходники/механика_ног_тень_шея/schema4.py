import numpy as np, json, cv2
from PIL import Image, ImageDraw, ImageFont
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
auth = json.load(open('/home/claude/work/cad.json'))['drv']; OUR = json.load(open('/home/claude/work/cad_V7.json'))['drv']
G = json.load(open('leg_geo3.json')); X = json.load(open('legfit2_x.json'))
V = '/home/claude/legmech/lay_fit2/'
x0, x1, y0, y1 = -40, 45, -52, 75; S = 9; W, H = (x1 - x0) * S, (y1 - y0) * S
def lay(f, fade):
    im = cv2.imread(V + f, -1); c0, c1 = int((x0 - xmin) * 25), int((x1 - xmin) * 25); r0, r1 = int((ymax - y1) * 25), int((ymax - y0) * 25)
    pad = np.zeros((r1 - r0, c1 - c0, 4), np.uint8); rr0, cc0 = max(r0, 0), max(c0, 0); sub = im[rr0:min(r1, im.shape[0]), cc0:min(c1, im.shape[1])]
    pad[rr0 - r0:rr0 - r0 + sub.shape[0], cc0 - c0:cc0 - c0 + sub.shape[1]] = sub
    im = cv2.resize(pad, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32); im[..., 3] *= fade; return im
bg = np.full((H, W, 3), 255, np.float32)
for f, fade in (('01_лист_нога_Л.png', .9), ('02_лист_нога_П.png', .9), ('05_p_платье_wb.png', .25), ('шея.png', .9), ('08_g_воротник.png', .35), ('09_g_голова.png', .25)):
    im = lay(f, fade); a = im[..., 3:4] / 255; bg = im[..., :3] * a + bg * (1 - a)
img = Image.new('RGB', (W, H + 330), 'white'); img.paste(Image.fromarray(cv2.cvtColor(bg.astype(np.uint8), cv2.COLOR_BGR2RGB)), (0, 0)); d = ImageDraw.Draw(img)
P = lambda w: ((w[0] - x0) * S, (y1 - w[1]) * S)
# seat top line
d.line([P((x0, -8.022 + 0.035 * x0)), P((x1, -8.022 + 0.035 * x1))], fill=(120, 120, 120), width=2)
T16a = Dm(auth['torso'][16])
def frame(hip_t, base, T):
    h = (T @ np.r_[hip_t, 1])[:2]; dd = base - h; a = np.arctan2(dd[1], dd[0])
    return np.array([[np.cos(a), -np.sin(a), h[0]], [np.sin(a), np.cos(a), h[1]], [0, 0, 1.]])
for key, col in (('legLg', (200, 0, 0)), ('legR', (0, 90, 200))):
    g = G[key]; hip_t, base = np.array(g['hip_torso']), np.array(g['base']); B16 = frame(hip_t, base, T16a)
    path = [(B16 @ np.linalg.inv(frame(hip_t, base, Dm(OUR['torso'][i]))) @ np.r_[base, 1])[:2] for i in range(54)]
    d.line([P(p) for p in path], fill=col, width=6)
    for w, r in ((g['hip_world16'], 9), (base, 7)):
        x, y = P(w); d.ellipse([x - r, y - r, x + r, y + r], outline=col, width=3)
# neck/head joint zone (behind the face, above where the collar can reach)
d.rectangle([P((-1, 72))[0], P((-1, 72))[1], P((13, 66))[0], P((13, 66))[1]], outline=(0, 140, 0), width=3)
d.line([P((-4, 64.6)), P((16, 64.6))], fill=(230, 120, 0), width=2)
fb = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 20); f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 16)
d.text((10, 8), 'Ноги и шея v4 (поза 16, вид спереди, мм)', font=fb, fill=(0, 0, 0))
gl, gr = G['legLg'], G['legR']
L = [((200, 0, 0), 'Левая от зрителя нога: ось бедра на корпусе (%.1f; %.1f),\nштифт основания (%.1f; %.1f), паз в ноге %.1f мм' % (*gl['hip_world16'], *gl['base'], gl['slot_len'])),
     ((0, 90, 200), 'Правая от зрителя нога: ось бедра на корпусе (%.1f; %.1f),\nштифт основания (%.1f; %.1f), паз в ноге %.1f мм' % (*gr['hip_world16'], *gr['base'], gr['slot_len'])),
     ((90, 90, 90), 'Пластины ног продлить вниз за сиденьем до пазов\n(ниже линии сиденья их не видно)'),
     ((0, 140, 0), 'Зелёная рамка: место склейки шеи (за воротником)\nс головой (перед воротником) через проставку'),
     ((230, 120, 0), 'Оранжевая линия: выше неё край воротника\nне поднимается ни в одном кадре (относительно головы)')]
for k, (c, t) in enumerate(L): d.multiline_text((10, H + 10 + 62 * k), t, font=f, fill=c, spacing=4)
img.save('/tmp/схема_ноги_и_шея_v4.png'); print(img.size)
