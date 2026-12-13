# Rotate each leg layer (canvas, pose 16) by the fitted angle about its painted edge point
import numpy as np, cv2, json, sys
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
X = json.load(open(sys.argv[2])); E = json.load(open('edge16_band.json')); D = sys.argv[1]
for key, f in (('legLg', '01_лист_нога_Л.png'), ('legR', '02_лист_нога_П.png')):
    x = X[key]; pe = np.array(E[key]['p']) + x[5] * np.array(E[key]['axis'])
    c = ((pe[0] - xmin) * 25, (ymax - pe[1]) * 25)
    im = cv2.imread(D + f, -1); M = cv2.getRotationMatrix2D(c, x[4], 1.0)
    # premultiplied warp to keep clean edges
    a = im[..., 3:4].astype(np.float32) / 255; pm = np.dstack([im[..., :3].astype(np.float32) * a, a * 255])
    w = cv2.warpAffine(pm, M, (im.shape[1], im.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    al = np.clip(w[..., 3], 0, 255); rgb = np.where(al[..., None] > 0, w[..., :3] / np.maximum(al[..., None] / 255, 1e-6), 0)
    out = np.dstack([np.clip(rgb, 0, 255), al]).round().astype(np.uint8); cv2.imwrite(D + f, out)
    print(f, 'rotated %.1f° about %s' % (x[4], np.round(pe, 2)))
