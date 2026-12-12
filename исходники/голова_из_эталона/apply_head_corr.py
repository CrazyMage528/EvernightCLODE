import numpy as np, cv2, sys
Cm = np.load('/home/claude/full/head_Cmed.npy')
H = cv2.imread(sys.argv[1], cv2.IMREAD_UNCHANGED)
im = H.astype(np.float32) / 255; im[..., :3] *= im[..., 3:4]
w = cv2.warpAffine(im, Cm[:2], (H.shape[1], H.shape[0]), flags=cv2.INTER_CUBIC)
a = np.clip(w[..., 3:4], 0, 1); rgb = np.where(a > 1e-4, w[..., :3] / np.maximum(a, 1e-4), 0)
out = (np.concatenate([np.clip(rgb, 0, 1), a], -1) * 255 + .5).astype(np.uint8); cv2.imwrite(sys.argv[2], out)
x = out; a = x[..., 3:4] / 255.; b = (x[..., :3] * a + np.array((0, 200, 0)) * (1 - a)).astype(np.uint8)
cv2.imwrite('/tmp/hz.png', np.hstack([cv2.resize(b[1150:2250, 850:1650], None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA), cv2.resize(b[1150:2250, 2350:3150], None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)]))
cv2.imwrite('/tmp/hfull.png', cv2.resize(b[300:2400, 700:3200], None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))
