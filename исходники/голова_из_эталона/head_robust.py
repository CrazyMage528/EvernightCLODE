import numpy as np, cv2
st = np.load('cad_head_stack.npy')                             # N,H,W,3 aligned head crops
N, H, W, _ = st.shape
excl = np.zeros((N, H, W), bool)
for i in range(N):
    hsv = cv2.cvtColor(st[i], cv2.COLOR_BGR2HSV); lum = cv2.cvtColor(st[i], cv2.COLOR_BGR2GRAY)
    fist = ((lum < 120) & (hsv[..., 1] < 110)).astype(np.uint8)
    white = ((lum > 200) & (hsv[..., 1] < 18)).astype(np.uint8)       # sleeves / cuffs (hair is pinker)
    m = cv2.dilate(fist, np.ones((9, 9), np.uint8)) | cv2.dilate(white, np.ones((5, 5), np.uint8))
    zone = np.zeros((H, W), np.uint8); zone[230:, :150] = 1; zone[200:, 400:] = 1   # where fists and sleeves pass (not the flower)
    excl[i] = (m & zone) > 0
cnt = (~excl).sum(0)
arr = st.astype(np.float32); arr[excl] = np.nan
med = np.nanmedian(arr, 0)
fallback = np.median(st, 0)
out = np.where((cnt >= 6)[..., None], med, fallback)
cv2.imwrite('cad_head_robust.png', np.clip(out, 0, 255).astype(np.uint8))
cv2.imwrite('cad_head_cnt.png', np.clip(cnt * 255 / N, 0, 255).astype(np.uint8))
print('min frames per px', cnt.min())
