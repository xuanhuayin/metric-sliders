"""Objective, CLIP-free lighting-key metric K for the steering probe.
Independent of CLIP/DINO so the probe's control measure is not circular."""
import numpy as np
from PIL import Image


def luma(pil):
    a = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    # Rec.601 luma
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def key_stats(pil):
    y = luma(pil)
    return {
        "mean_luma": float(y.mean()),
        "dark_frac": float((y < 0.2).mean()),      # fraction of near-black pixels
        "bright_frac": float((y > 0.8).mean()),
        "contrast": float(y.std()),
    }


def sat_scalar(pil):
    """Mean HSV saturation in [0,1] — independent of the brightness metric, so we
    can check whether the brightness slider leaves saturation untouched."""
    import colorsys
    a = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    mx = a.max(-1); mn = a.min(-1)
    return float(np.where(mx > 1e-6, (mx - mn) / np.clip(mx, 1e-6, None), 0.0).mean())


def warm_scalar(pil):
    """Warmth: mean(R) - mean(B) in [-1,1]. Positive = warm, negative = cool."""
    a = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    return float((a[..., 0] - a[..., 2]).mean())


def contrast_scalar(pil):
    """Contrast: std of luma."""
    return key_stats(pil)["contrast"]


def luma_scalar(pil):
    """Pure mean luma (orthogonal-basis brightness)."""
    return float(luma(pil).mean())


def light_dir_scalar(pil):
    """Lighting direction: right-half mean luma minus left-half mean luma."""
    y = luma(pil)
    w = y.shape[1]
    return float(y[:, w // 2:].mean() - y[:, : w // 2].mean())


def tint_scalar(pil):
    """Tint O2: (R+B)/2 - G. Positive = magenta, negative = green."""
    a = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    return float(((a[..., 0] + a[..., 2]) / 2 - a[..., 1]).mean())


def key_scalar(pil):
    """Single 'lighting key' score in ~[0,1]: high => bright/high-key, low => dark/low-key.
    Combines mean luma and (inverted) dark-pixel fraction."""
    s = key_stats(pil)
    return 0.5 * s["mean_luma"] + 0.5 * (1.0 - s["dark_frac"])


if __name__ == "__main__":
    import sys
    from pathlib import Path
    for p in sys.argv[1:]:
        pil = Image.open(p)
        s = key_stats(pil)
        print(f"{Path(p).name:55s} K={key_scalar(pil):.3f} "
              f"luma={s['mean_luma']:.3f} dark={s['dark_frac']:.3f} contrast={s['contrast']:.3f}")


def edge_scalar(pil):
    """Edge/sharpness energy: mean |grad| of luma (held-out metric)."""
    y = luma(pil)
    return float(np.abs(np.diff(y, axis=1)).mean() + np.abs(np.diff(y, axis=0)).mean())


def vignette_scalar(pil):
    """Centre luma minus border luma (held-out metric)."""
    y = luma(pil); h, w = y.shape
    ctr = y[h//4:3*h//4, w//4:3*w//4].mean()
    m = np.ones_like(y); m[h//4:3*h//4, w//4:3*w//4] = 0
    return float(ctr - (y*m).sum()/max(m.sum(), 1))


def green_scalar(pil):
    """Mean green channel (held-out metric)."""
    a = np.asarray(pil.convert("RGB"), dtype=np.float32)/255.0
    return float(a[..., 1].mean())


def aesthetic_scalar(pil):
    """CLIP alignment with an aesthetic prompt (learned metric, eval side)."""
    import torch
    from learned_metric import A_torch
    a = np.asarray(pil.convert("RGB"), dtype=np.float32)/255.0
    t = torch.from_numpy(a).permute(2, 0, 1)[None].cuda()
    with torch.no_grad():
        return float(A_torch(t))
