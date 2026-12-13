# Canvas layers (3322x4380, 25 px/mm, pose 16) -> the simulator's part images (template px), using the stored binding.
# tpl px -> canvas px = M_src (art px -> canvas) @ diag(f): f = (template mm per px * 25) / (canvas px per art px)
import json, base64, sys, numpy as np, cv2
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json'))
AF = json.load(open('afit_R.json')); T = json.load(open('tpl_G.json'))
def dec(s): return cv2.imdecode(np.frombuffer(base64.b64decode(s.split(',')[1]), np.uint8), cv2.IMREAD_UNCHANGED)
def enc(im): ok, b = cv2.imencode('.png', im); return 'data:image/png;base64,' + base64.b64encode(b.tobytes()).decode()
def tpl2canvas(lid):
    L = [l for l in B['layers'] if l['id'] == lid][0]
    M = np.vstack([np.array(L['src_affine_to_canvas']), [0, 0, 1]])
    a = AF[lid]; sx = np.linalg.norm(M[:2, 0]); sy = np.linalg.norm(M[:2, 1])
    return M @ np.diag([a['sx'] * 25 / sx, a['sy'] * 25 / sy, 1])
def canvas2tpl(canvas_rgba, lid, size, S=2, pad=(0, 0)):
    M = tpl2canvas(lid) @ np.array([[1, 0, -pad[0]], [0, 1, -pad[1]], [0, 0, 1.]]) @ np.diag([1 / S, 1 / S, 1])
    im = canvas_rgba.astype(np.float32) / 255; im[..., :3] *= im[..., 3:4]
    w = cv2.warpAffine(im, M[:2], (size[0] * S, size[1] * S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0, 0))
    w = cv2.resize(w, size, interpolation=cv2.INTER_AREA)
    a = w[..., 3:4]; rgb = np.where(a > 1e-4, w[..., :3] / np.maximum(a, 1e-4), 0)
    return (np.concatenate([np.clip(rgb, 0, 1), np.clip(a, 0, 1)], -1) * 255 + .5).astype(np.uint8)
if __name__ == '__main__':
    src_dir, out_json = sys.argv[1:3]
    out = dict(T)
    for L in B['layers']:
        lid = L['id']; old = dec(T['img_' + lid]); h, w = old.shape[:2]
        can = cv2.imread(f"{src_dir}/{L['file']}", cv2.IMREAD_UNCHANGED)
        # if the new drawing goes past the old part image, grow the image evenly on both sides (it is drawn centred, so nothing moves)
        ys, xs = np.where(can[..., 3] > 0); Mi = np.linalg.inv(tpl2canvas(lid))
        p = Mi @ np.vstack([xs, ys, np.ones_like(xs)])
        px = int(np.ceil(max(0, -p[0].min(), p[0].max() - w))) + 2 if (p[0].min() < 0 or p[0].max() > w) else 0
        py = int(np.ceil(max(0, -p[1].min(), p[1].max() - h))) + 2 if (p[1].min() < 0 or p[1].max() > h) else 0
        if px or py: print(f'   grow {lid} by {px},{py} px per side')
        new = canvas2tpl(can, lid, (w + 2 * px, h + 2 * py), pad=(px, py))
        # check: the old part image put back on the canvas vs the new canvas layer (silhouette agreement)
        back = cv2.warpAffine(old[..., 3], tpl2canvas(lid)[:2], (can.shape[1], can.shape[0]), flags=cv2.INTER_LINEAR) > 128
        cur = can[..., 3] > 128; iou = (back & cur).sum() / max(1, (back | cur).sum())
        lost = (cur & (cv2.warpAffine(np.ones((h, w), np.uint8), tpl2canvas(lid)[:2], (can.shape[1], can.shape[0])) == 0)).sum()
        print(f"{lid:14s} tpl {w}x{h}  silhouette IoU old/new {iou:.3f}  canvas px outside part image {lost}")
        out['img_' + lid] = enc(new)
    out['img_шея'] = enc(np.zeros((8, 8, 4), np.uint8))            # no separate neck in this version: neck is drawn on the head
    json.dump(out, open(out_json, 'w'))
