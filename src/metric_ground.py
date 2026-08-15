"""Metric-grounded disentanglement utilities.

1) Fit a linear map latent(4ch) -> RGB(3ch) at latent resolution (cheap,
   differentiable preview of x0_pred).
2) Differentiable K (brightness) / S (saturation) computed on that preview,
   used as training-time effect / disentanglement losses.
"""
import numpy as np
import torch

NPZ = "runs/latent_rgb_map.npz"


# ---------- fitting (run once) ----------
def fit_latent_rgb(manifest_csv="runs/probe_data/manifest.csv", n_images=60,
                   size=768, out=NPZ, model="sdxl"):
    import pandas as pd
    from PIL import Image
    from diffusers import AutoencoderKL
    from sdxl_utils import sdxl_path, sd15_path, flux_path

    device = "cuda"
    path = {"sdxl": sdxl_path, "sd15": sd15_path, "flux": flux_path}[model]()
    # fp32: the original SDXL VAE numerically overflows (NaN) in fp16
    kw = dict(subfolder="vae", torch_dtype=torch.float32)
    if model in ("sdxl", "sd15"):
        kw["variant"] = "fp16"
    vae = AutoencoderKL.from_pretrained(path, **kw).to(device).eval()
    shift = float(getattr(vae.config, "shift_factor", 0) or 0)
    scale = float(vae.config.scaling_factor)
    df = pd.read_csv(manifest_csv).sample(n_images, random_state=0)
    X, Y = [], []
    lat_res = size // 8
    nch = vae.config.latent_channels
    with torch.no_grad():
        for _, r in df.iterrows():
            img = Image.open(r["image_path"]).convert("RGB").resize((size, size))
            a = np.asarray(img, np.float32) / 255.0
            px = torch.from_numpy(a * 2 - 1).permute(2, 0, 1)[None].to(device)
            lat = (vae.encode(px).latent_dist.mean[0] - shift) * scale             # (C,h,w)
            rgb = np.asarray(img.resize((lat_res, lat_res)), np.float32) / 255.0   # (h,w,3)
            X.append(lat.float().cpu().numpy().reshape(nch, -1).T)                 # (N,C)
            Y.append(rgb.reshape(-1, 3))                                           # (N,3)
    X = np.concatenate(X); Y = np.concatenate(Y)
    ok = np.isfinite(X).all(1) & np.isfinite(Y).all(1)                            # drop fp16 NaN/inf
    X, Y = X[ok].astype(np.float64), Y[ok].astype(np.float64)
    Xb = np.concatenate([X, np.ones((len(X), 1))], 1)                             # bias col
    # ridge-regularized normal equations (robust where lstsq's SVD fails)
    A = Xb.T @ Xb + 1e-3 * np.eye(nch + 1)
    W = np.linalg.solve(A, Xb.T @ Y)                                              # (C+1,3)
    pred = Xb @ W
    ss_res = ((Y - pred) ** 2).sum(0); ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    r2 = 1 - ss_res / ss_tot
    np.savez(out, W=W[:nch].astype(np.float32), b=W[nch].astype(np.float32))
    print(f"[{model}] fit on {len(X)} px  R^2(RGB) = {np.round(r2, 3)}  -> {out}")
    return r2


# ---------- differentiable metrics ----------
def load_map(device, path=NPZ):
    z = np.load(path)
    W = torch.tensor(z["W"], device=device)      # (4,3)
    b = torch.tensor(z["b"], device=device)      # (3,)
    return W, b


def latent_to_rgb(lat, W, b):
    """lat (B,4,H,W) -> approx RGB (B,3,H,W), clamped softly to [0,1]."""
    rgb = torch.einsum("bchw,cd->bdhw", lat.float(), W) + b[None, :, None, None]
    return rgb.clamp(0, 1)


def K_torch(rgb):
    """Brightness key: mean luma + (1 - dark fraction proxy). Differentiable."""
    y = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    dark = torch.sigmoid((0.2 - y) * 20).mean(dim=(1, 2))   # soft "y<0.2" fraction
    return 0.5 * y.mean(dim=(1, 2)) + 0.5 * (1 - dark)      # (B,)


def S_torch(rgb):
    """Mean HSV-style saturation, differentiable."""
    mx = rgb.max(dim=1).values
    mn = rgb.min(dim=1).values
    return ((mx - mn) / mx.clamp_min(1e-3)).mean(dim=(1, 2))  # (B,)


def W_torch(rgb):
    """Warmth: mean(R) - mean(B). Positive = warm/golden, negative = cool/blue."""
    return (rgb[:, 0] - rgb[:, 2]).mean(dim=(1, 2))           # (B,)


def C_torch(rgb):
    """Contrast: std of luma. High = punchy, low = flat/faded."""
    y = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    return y.flatten(1).std(dim=1)                            # (B,)


# ---- orthogonal-basis metrics: {Y-mean, Y-std, O1, O2} are linearly
# independent image statistics, so mutual-exclusion constraints are feasible
# by construction (unlike saturation, which is the radial norm of O1/O2)
def Y_torch(rgb):
    """Pure luma mean (orthogonal-basis brightness)."""
    return (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]).mean(dim=(1, 2))


def L_torch(rgb):
    """Lighting direction: mean luma of the right half minus the left half.

    Chosen because it is the one kind of photometric change a post-hoc operator
    cannot honestly imitate. A global curve cannot move a light source at all,
    and a left-right ramp reproduces this statistic while leaving every cast
    shadow pointing the original way. It is also low frequency, so unlike edge
    energy it survives the latent-resolution preview the loss reads from.
    """
    y = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    w = y.shape[-1]
    return y[..., w // 2:].mean(dim=(1, 2)) - y[..., : w // 2].mean(dim=(1, 2))


def T_torch(rgb):
    """Tint opponent axis O2: (R+B)/2 - G. Positive = magenta, negative = green."""
    return ((rgb[:, 0] + rgb[:, 2]) / 2 - rgb[:, 1]).mean(dim=(1, 2))


if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "sdxl"
    size = {"sdxl": 768, "sd15": 512, "flux": 512}[model]
    out = NPZ if model == "sdxl" else f"runs/latent_rgb_map_{model}.npz"
    fit_latent_rgb(size=size, out=out, model=model)
