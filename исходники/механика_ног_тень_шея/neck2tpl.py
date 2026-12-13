# Neck canvas layer -> simulator part image in the head's frame (the 'шея' part shares the head's placement and driver)
import json, sys, numpy as np, cv2
sys.argv, args = sys.argv[:1], sys.argv[1:]
exec(open('layers2tpl.py').read().split("if __name__ == '__main__':")[0])
canvas_png, tpl_json = args
out = json.load(open(tpl_json)); old = dec(T['img_g_голова']); h, w = old.shape[:2]
can = cv2.imread(canvas_png, cv2.IMREAD_UNCHANGED); ys, xs = np.where(can[..., 3] > 0)
p = np.linalg.inv(tpl2canvas('g_голова')) @ np.vstack([xs, ys, np.ones_like(xs)])
px = int(np.ceil(max(0, -p[0].min(), p[0].max() - w))) + 2; py = int(np.ceil(max(0, -p[1].min(), p[1].max() - h))) + 2
neck = canvas2tpl(can, 'g_голова', (w + 2 * px, h + 2 * py), pad=(px, py))
print('neck image %dx%d (head frame %dx%d, grown %d,%d per side)' % (neck.shape[1], neck.shape[0], w, h, px, py))
out['img_шея'] = enc(neck); json.dump(out, open(tpl_json, 'w'))
