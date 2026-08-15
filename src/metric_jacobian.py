"""Metric-Jacobian controllability analysis (scale-invariant replacement for the
refuted gradient-norm 'law').

Each metric is first normalised by its own natural variation scale s_k measured
on the image distribution:

    Mbar_k = (M_k - mu_k) / s_k

so that rescaling a metric (M -> c*M, hence s -> c*s) leaves everything below
unchanged -- this is exactly what the raw gradient-norm rule failed to do.

With the normalised Jacobian J = d Mbar / d z  (K x D) we compute

  sigma_min(J)      joint controllability of the whole metric set
  kappa(J)          conditioning of the control problem
  chi_k             residual controllability of metric k:
                    || P_Null(J_-k) gbar_k ||  /  || gbar_k ||
                    = how much of metric k's direction survives after removing
                      everything spanned by the other metrics.

chi_k answers the question the cosine and the norm each answered only halfway:
a metric with a huge gradient that lies inside the span of the others is still
uncontrollable; a small-gradient metric with a unique component may be fine."""
import argparse, json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from diffusers import AutoencoderKL

from metric_ground import (load_map, latent_to_rgb, K_torch, S_torch, W_torch,
                           C_torch, Y_torch, T_torch)
from prospective_predict import E_torch, V_torch, G_torch
from learned_metric import A_torch
from sdxl_utils import sdxl_path, sd15_path

METRICS = {"K": K_torch, "S": S_torch, "W": W_torch,
           "C": C_torch, "Y": Y_torch, "T": T_torch,
           "E": E_torch, "V": V_torch, "G": G_torch, "A": A_torch}


def collect(data_dir, n_images, size, device, scale_overrides=None, model='sdxl'):
    """Return per-image metric values and latent-space gradients."""
    path = sdxl_path() if model == "sdxl" else sd15_path()
    vae = AutoencoderKL.from_pretrained(path, subfolder="vae", variant="fp16",
                                        torch_dtype=torch.float32).to(device).eval()
    vae.requires_grad_(False)
    Wm, bm = load_map(device, "runs/latent_rgb_map.npz" if model == "sdxl"
                      else f"runs/latent_rgb_map_{model}.npz")
    df = pd.read_csv(Path(data_dir) / "manifest.csv").sample(
        n_images, random_state=0).to_dict("records")
    keys = list(METRICS)
    scale_overrides = scale_overrides or {}

    vals = {k: [] for k in keys}
    grads = {k: [] for k in keys}
    for r in df:
        img = Image.open(r["image_path"]).convert("RGB").resize((size, size))
        px = (torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1)
              .permute(2, 0, 1)[None].to(device))
        with torch.no_grad():
            lat0 = vae.encode(px).latent_dist.mean * vae.config.scaling_factor
        for k, fn in METRICS.items():
            c = scale_overrides.get(k, 1.0)
            z = lat0.clone().requires_grad_(True)
            v = c * fn(latent_to_rgb(z, Wm, bm)).sum()
            g, = torch.autograd.grad(v, z)
            vals[k].append(float(v))
            grads[k].append(g.flatten().float().cpu().numpy())
    return keys, vals, grads


def analyse(keys, vals, grads):
    """Normalise per metric by its own robust spread, then compute the spectrum."""
    # s_k = robust scale of the metric over the image distribution
    s = {k: float(np.percentile(vals[k], 95) - np.percentile(vals[k], 5)) or 1.0
         for k in keys}
    # normalised mean gradient direction per metric
    gbar = {}
    for k in keys:
        G = np.stack(grads[k]) / s[k]
        gbar[k] = G.mean(0)                      # average control direction
    M = np.stack([gbar[k] for k in keys])        # K x D normalised Jacobian

    sv = np.linalg.svd(M, compute_uv=False)
    chi = {}
    for i, k in enumerate(keys):
        others = np.delete(M, i, axis=0)
        # project g_k onto the null space of the others: g - others^+ (others g)
        # least-squares removal of the others' span
        coef, *_ = np.linalg.lstsq(others.T, M[i], rcond=None)
        resid = M[i] - others.T @ coef
        chi[k] = float(np.linalg.norm(resid) / (np.linalg.norm(M[i]) + 1e-12))
    G = M @ M.T                                  # K x K normalised Gram matrix
    return dict(keys=keys, scales=s, sigma=sv.tolist(),
                sigma_min=float(sv[-1]), sigma_max=float(sv[0]),
                cond=float(sv[0] / (sv[-1] + 1e-12)),
                chi=chi, norms={k: float(np.linalg.norm(gbar[k])) for k in keys},
                gram=G.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="runs/probe_data")
    ap.add_argument("--n-images", type=int, default=40)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--scale-test", default=None,
                    help="e.g. 'T=100' — rescale a metric to verify invariance")
    ap.add_argument("--model", default="sdxl", choices=["sdxl","sd15"])
    ap.add_argument("--out", default="runs/metric_jacobian.json")
    args = ap.parse_args()
    device = "cuda"

    overrides = {}
    if args.scale_test:
        for part in args.scale_test.split(","):
            k, c = part.split("=")
            overrides[k.strip()] = float(c)
        print("scale overrides:", overrides)

    keys, vals, grads = collect(args.data_dir, args.n_images, args.size, device,
                                overrides, args.model)
    res = analyse(keys, vals, grads)

    print("\n=== normalised metric-Jacobian spectrum ===")
    print("singular values:", np.round(res["sigma"], 4).tolist())
    print(f"sigma_min = {res['sigma_min']:.4f}   cond = {res['cond']:.1f}")
    print("\n=== per-metric residual controllability chi_k ===")
    print(f"{'metric':7s} {'chi':>8s} {'|gbar|':>10s}   (chi ~ 1 独立, chi ~ 0 被张成)")
    for k in sorted(res["chi"], key=lambda x: -res["chi"][x]):
        print(f"{k:7s} {res['chi'][k]:8.4f} {res['norms'][k]:10.3f}")

    Path(args.out).write_text(json.dumps(res, indent=2))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
