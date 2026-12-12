# Move our head layer to where the author's head sits relative to the head driver (median over the cycle).
import numpy as np, cv2, json
Cs = np.load('head_corr.npy')               # saved as inv(T) inv(E) T  -> invert to get ours -> reference
Cs = np.array([np.linalg.inv(c) for c in Cs])
P = np.array([1850, 1450, 1.])
s = np.array([np.sqrt(np.linalg.det(c[:2, :2])) for c in Cs]); th = np.array([np.arctan2(c[1, 0], c[0, 0]) for c in Cs])
d = np.array([(c @ P)[:2] - P[:2] for c in Cs])
sm, tm, dm = np.median(s), np.median(th), np.median(d, 0)
print('scale %.4f (sd %.4f)  rot %.2f deg (sd %.2f)  shift at eyes %.1f %.1f px (sd %.1f %.1f)' % (sm, s.std(), np.degrees(tm), np.degrees(th).std(), *dm, *d.std(0)))
c, si = np.cos(tm) * sm, np.sin(tm) * sm
Rm = np.array([[c, -si], [si, c]]); t = P[:2] + dm - Rm @ P[:2]
Cm = np.vstack([np.hstack([Rm, t[:, None]]), [0, 0, 1]]); np.save('head_Cmed.npy', Cm)
H = cv2.imread('/home/claude/face/head_ref_hair2.png', cv2.IMREAD_UNCHANGED)
im = H.astype(np.float32) / 255; im[..., :3] *= im[..., 3:4]
w = cv2.warpAffine(im, Cm[:2], (H.shape[1], H.shape[0]), flags=cv2.INTER_CUBIC)
a = np.clip(w[..., 3:4], 0, 1); rgb = np.where(a > 1e-4, w[..., :3] / np.maximum(a, 1e-4), 0)
out = (np.concatenate([np.clip(rgb, 0, 1), a], -1) * 255 + .5).astype(np.uint8)
cv2.imwrite('/home/claude/face/head_ref_hair3.png', out)
# does it still fit the head art rectangle?
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); L = [l for l in B['layers'] if l['id'] == 'g_голова'][0]
M = np.vstack([np.array(L['src_affine_to_canvas']), [0, 0, 1]]); Mi = np.linalg.inv(M)
ys, xs = np.where(out[..., 3] > 0); pts = Mi @ np.vstack([xs, ys, np.ones_like(xs)])
print('art coords x %.0f..%.0f (0..1730)  y %.0f..%.0f (0..1502)' % (pts[0].min(), pts[0].max(), pts[1].min(), pts[1].max()))
