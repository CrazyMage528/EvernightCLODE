# Canvas-space layer (3322x4380, from the PSD) -> the part's own art image space, using the stored binding.
# usage: canvas2art.py layer_canvas.png layer_id out.png
import json, sys, numpy as np, cv2
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json'))
SIZE = {'g_воротник': (894, 1677), 'g_голова': (1730, 1502)}   # art4 image sizes (w, h)
src, lid, out = sys.argv[1:4]
L = [l for l in B['layers'] if l['id'] == lid][0]
M = np.array(L['src_affine_to_canvas'], np.float64)            # art px -> canvas px
W, H = SIZE[lid]; S = 2                                         # warp at 2x, then area-downsample
M2 = M @ np.array([[1 / S, 0, 0], [0, 1 / S, 0], [0, 0, 1]])
im = cv2.imread(src, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
im[..., :3] *= im[..., 3:4]                                     # premultiply so edges don't pick up black
w = cv2.warpAffine(im, M2, (W * S, H * S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                   borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
w = cv2.resize(w, (W, H), interpolation=cv2.INTER_AREA)
a = w[..., 3:4]; rgb = np.where(a > 1e-4, w[..., :3] / np.maximum(a, 1e-4), 0)
cv2.imwrite(out, (np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)], -1) * 255 + .5).astype(np.uint8))
