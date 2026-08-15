"""Stage 1 for every metric we might expose, including the held-out ones.

Training never sees a VAE decode. It reads every metric off a linear latent->RGB
preview (R^2 ~ 0.93). That preview has an error floor, and a metric whose natural
spread across real images sits BELOW that floor gets a training signal that is
mostly proxy noise -- the optimiser can satisfy the loss on the preview while the
true decoded metric does whatever it likes.

For each metric M we report
    proxy RMSE      rms( M(linear(z)) - M(decode(z)) )   over real latents
    natural spread  sigma_M                              (runs/mj_base.json)
    SNR             natural spread / proxy RMSE
An SNR below ~1 means the metric is not trainable through this proxy.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKL

from metric_ground import (load_map, latent_to_rgb, K_torch, S_torch, W_torch,
                           C_torch, Y_torch, T_torch, L_torch)
from prospective_predict import E_torch, V_torch, G_torch
from sdxl_utils import sdxl_path

# The held-out metrics are included here because Stage 1 has to be run BEFORE
# committing a training run to a new attribute -- that is the whole point of it.
TORCH_M = {"K": K_torch, "S": S_torch, "W": W_torch, "C": C_torch,
           "Y": Y_torch, "T": T_torch,
           "L": L_torch, "E": E_torch, "V": V_torch, "G": G_torch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default="runs/main5_eval/img")
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--jacobian", default="runs/mj_base.json")
    ap.add_argument("--out", default="runs/proxy_error_ext.json")
    args = ap.parse_args()
    device = "cuda"

    # only the fp16 variant is cached locally, but it must be RUN in fp32 --
    # the original SDXL VAE overflows to NaN in fp16
    vae = AutoencoderKL.from_pretrained(
        sdxl_path(), subfolder="vae", variant="fp16",
        torch_dtype=torch.float32).to(device).eval()
    Wm, bm = load_map(device)
    nat = json.loads(Path(args.jacobian).read_text())["scales"]

    # Shuffle before truncating. Sorted filenames begin with the brightness
    # slider's sweep, so taking the first N silently samples one attribute's
    # images and mis-states the preview error for every other metric --
    # that is why two inconsistent sets of SNR values existed.
    paths = sorted(Path(args.img_dir).glob("*.png"))
    np.random.default_rng(0).shuffle(paths)
    paths = paths[: args.n]
    if not paths:
        raise SystemExit(f"no images under {args.img_dir}")
    print(f"encoding {len(paths)} images through the VAE...")

    err = {k: [] for k in TORCH_M}
    true_vals = {k: [] for k in TORCH_M}
    with torch.no_grad():
        for p in paths:
            im = Image.open(p).convert("RGB").resize((args.size, args.size))
            x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1.0)
            x = x.permute(2, 0, 1)[None].to(device)
            z = vae.encode(x).latent_dist.mean * vae.config.scaling_factor
            proxy = latent_to_rgb(z, Wm, bm)                 # what training sees
            recon = (vae.decode(z / vae.config.scaling_factor).sample
                     .clamp(-1, 1) + 1) / 2                  # ground truth
            for k, fn in TORCH_M.items():
                a = float(fn(proxy)); b = float(fn(recon))
                err[k].append(a - b); true_vals[k].append(b)

    rows = []
    print(f"\n{'metric':7s} {'proxy RMSE':>11s} {'bias':>9s} {'nat spread':>11s} "
          f"{'SNR':>7s}  verdict")
    for k in TORCH_M:
        e = np.array(err[k])
        rmse = float(np.sqrt((e ** 2).mean()))
        sd = float(nat.get(k, np.std(true_vals[k])))
        snr = sd / max(rmse, 1e-12)
        v = ("trainable" if snr >= 3 else
             "marginal" if snr >= 1 else "NOT TRAINABLE (proxy noise dominates)")
        rows.append(dict(metric=k, proxy_rmse=rmse, bias=float(e.mean()),
                         natural_spread=sd, snr=snr, verdict=v))
        print(f"{k:7s} {rmse:11.5f} {e.mean():+9.5f} {sd:11.5f} {snr:7.2f}  {v}")

    Path(args.out).write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {args.out}")
    print("SNR < 1 => the loss can be satisfied on the preview while the true "
          "decoded metric is unconstrained.")


if __name__ == "__main__":
    main()
