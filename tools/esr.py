import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, cv2, sys

class RDB(nn.Module):
    def __init__(s, nf=64, gc=32):
        super().__init__()
        s.conv1 = nn.Conv2d(nf, gc, 3, 1, 1); s.conv2 = nn.Conv2d(nf+gc, gc, 3, 1, 1)
        s.conv3 = nn.Conv2d(nf+2*gc, gc, 3, 1, 1); s.conv4 = nn.Conv2d(nf+3*gc, gc, 3, 1, 1)
        s.conv5 = nn.Conv2d(nf+4*gc, nf, 3, 1, 1); s.lrelu = nn.LeakyReLU(0.2, True)
    def forward(s, x):
        x1 = s.lrelu(s.conv1(x)); x2 = s.lrelu(s.conv2(torch.cat((x, x1), 1)))
        x3 = s.lrelu(s.conv3(torch.cat((x, x1, x2), 1))); x4 = s.lrelu(s.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = s.conv5(torch.cat((x, x1, x2, x3, x4), 1)); return x5*0.2+x

class RRDB(nn.Module):
    def __init__(s, nf, gc=32):
        super().__init__(); s.rdb1 = RDB(nf, gc); s.rdb2 = RDB(nf, gc); s.rdb3 = RDB(nf, gc)
    def forward(s, x): return s.rdb3(s.rdb2(s.rdb1(x)))*0.2+x

class RRDBNet(nn.Module):
    def __init__(s, nb=6, nf=64, gc=32):
        super().__init__()
        s.conv_first = nn.Conv2d(3, nf, 3, 1, 1); s.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        s.conv_body = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        s.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_last = nn.Conv2d(nf, 3, 3, 1, 1); s.lrelu = nn.LeakyReLU(0.2, True)
    def forward(s, x):
        f = s.conv_first(x); f = f+s.conv_body(s.body(f))
        f = s.lrelu(s.conv_up1(F.interpolate(f, scale_factor=2, mode='nearest')))
        f = s.lrelu(s.conv_up2(F.interpolate(f, scale_factor=2, mode='nearest')))
        return s.conv_last(s.lrelu(s.conv_hr(f)))

_net = None
def net():
    global _net
    if _net is None:
        m = RRDBNet(); sd = torch.load('/home/claude/esr/anime6B.pth', map_location='cpu')
        m.load_state_dict(sd.get('params_ema', sd.get('params', sd)), strict=True); m.eval(); _net = m
        torch.set_num_threads(max(1, torch.get_num_threads()))
    return _net

def upscale(bgr, tile=192, pad=12):
    """bgr uint8 -> 4x bgr uint8 (tiled)"""
    img = torch.from_numpy(bgr[..., ::-1].astype(np.float32)/255).permute(2, 0, 1)[None]
    _, _, H, W = img.shape; out = torch.zeros(1, 3, H*4, W*4)
    with torch.no_grad():
        for y in range(0, H, tile):
            for x in range(0, W, tile):
                y0, x0 = max(0, y-pad), max(0, x-pad); y1, x1 = min(H, y+tile+pad), min(W, x+tile+pad)
                o = net()(img[..., y0:y1, x0:x1])
                oy, ox = (y-y0)*4, (x-x0)*4; h, w = min(tile, H-y)*4, min(tile, W-x)*4
                out[..., y*4:y*4+h, x*4:x*4+w] = o[..., oy:oy+h, ox:ox+w]
    return (out[0].permute(1, 2, 0).clamp(0, 1).numpy()[..., ::-1]*255).round().astype(np.uint8)

def sharpen_sprite(path_in, path_out, final_scale=0.5):
    """RGBA sprite -> AI-restored sprite at final_scale*4 of the input size (default 2x)."""
    s = cv2.imread(path_in, cv2.IMREAD_UNCHANGED); a = s[..., 3]
    rgb = s[..., :3].copy()
    # extend colours outward so the edge doesn't pick up the dark background
    m = (a > 128).astype(np.uint8); inp = cv2.inpaint(rgb, 1-m, 5, cv2.INPAINT_TELEA)
    up = upscale(inp)
    h, w = a.shape; W2, H2 = int(w*4*final_scale), int(h*4*final_scale)
    up = cv2.resize(up, (W2, H2), interpolation=cv2.INTER_AREA)
    a2 = cv2.resize(a, (W2, H2), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(path_out, np.dstack([up, a2]))

if __name__ == '__main__':
    sharpen_sprite(sys.argv[1], sys.argv[2])
