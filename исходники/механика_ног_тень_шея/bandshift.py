# Shorten the painted shadow on the thighs: slide the leg's own interior paint up along the leg by d mm
# (the shadow edge keeps its shape, softness and colours); the outline is kept.
import numpy as np, cv2, sys
import scipy.ndimage as ndi
V = '/mnt/user-data/uploads/Фигурка-качалка/Слои_по_эталонам_v5/слои_PNG/'; OUT = sys.argv[1]
O = np.array([16, 8, 48], np.float32)
for f, d_mm in (('01_лист_нога_Л.png', float(sys.argv[2])), ('02_лист_нога_П.png', float(sys.argv[3]))):
    im = cv2.imread(V + f, -1); a = im[..., 3] > 0; col = im[..., :3].astype(np.float32); lum = col.mean(-1)
    ys, xs = np.where(im[..., 3] > 128); P = np.c_[xs, ys].astype(float); mu = P.mean(0)
    w_, v_ = np.linalg.eigh(np.cov((P - mu).T)); ax = v_[:, np.argmax(w_)]; ax = ax if ax[1] > 0 else -ax
    interior = (im[..., 3] > 250) & (lum > 200)
    core = cv2.erode(interior.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0          # paint away from the edge shading
    _, (iy, ix) = ndi.distance_transform_edt(~interior, return_indices=True)
    oldI = col[iy, ix]
    _, (cy, cx) = ndi.distance_transform_edt(~core, return_indices=True)
    src = np.where(interior[..., None], col, col[cy, cx])                                    # paint field: real inside, core colours outside                                                     # interior paint, extended everywhere
    sh = d_mm * 25; H, W = lum.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    newI = cv2.remap(src.astype(np.float32), (gx + ax[0] * sh).astype(np.float32), (gy + ax[1] * sh).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    k = np.clip((lum - O.mean()) / np.maximum(oldI.mean(-1) - O.mean(), 1), 0, 1)[..., None]
    im[..., :3] = np.where(a[..., None], np.clip(col + k * (newI - oldI), 0, 255), col).astype(np.uint8)
    cv2.imwrite(f'{OUT}/{f}', im); print(f, 'shadow edge moved up by %.1f mm' % d_mm)
