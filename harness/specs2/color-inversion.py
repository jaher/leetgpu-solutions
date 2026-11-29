# Phase-2 spec: color-inversion (LeetGPU #7).
# IN-PLACE inversion of RGB (channels 0-2), alpha (channel 3) unchanged,
# uint8 (h*w*4). Compared exactly. Perf 4096x5120.
import torch

_expected = {}


def cases():
    out = []
    t = torch.tensor([255, 0, 128, 255, 0, 255, 0, 255], device="cuda",
                     dtype=torch.uint8)
    out.append((t, 1, 2))
    for w, h in [(3, 1), (1, 3), (517, 307), (4096, 5120)]:
        img = torch.randint(0, 256, (w * h * 4,), device="cuda", dtype=torch.uint8)
        out.append((img, w, h))
    for img, w, h in out:
        v = img.view(h, w, 4)
        exp = v.clone()
        exp[:, :, :3] = 255 - exp[:, :, :3]
        # keep the expected FLAT (same shape as the mutated image — torch.equal
        # requires identical shapes)
        _expected[id(img)] = exp.reshape(-1)
    return out


def check(args):
    img, w, h = args
    return torch.equal(img, _expected[id(img)])
