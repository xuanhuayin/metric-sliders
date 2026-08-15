"""③ PROSPECTIVE PREDICTION — write predictions down BEFORE training.

The refuted 'sensitivity law' was fitted and scored on the same 30 instances.
This script instead:
  1. freezes a scale-invariant rule derived only from already-seen metrics,
  2. emits predictions for UNSEEN metrics (feasible? expected cross-drift?),
  3. writes them to a timestamped file that is never modified afterwards.
Training and scoring happen later; `--score` then compares sealed predictions
against measured outcomes.

Frozen rule (scale-invariant, no free parameters fitted on the test metrics):
  demand_k  = m_k / s_k          requested move in units of the metric's own
                                 natural spread  -> feasible iff demand <= 1
  chi_k                          residual controllability after removing the
                                 span of the co-trained metrics
  predicted_feasible = (demand_k <= 1.0) and (chi_k >= 0.2)
  predicted_drift    = (1 - chi_k) * demand_k     (rough magnitude proxy)
"""
import argparse, json, hashlib
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from metric_ground import load_map, latent_to_rgb

# ---- unseen metrics: NOT used to build the rule ----
def E_torch(rgb):
    """Edge/sharpness energy: mean |grad| of luma."""
    y = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    dx = (y[:, :, 1:] - y[:, :, :-1]).abs().mean(dim=(1, 2))
    dy = (y[:, 1:, :] - y[:, :-1, :]).abs().mean(dim=(1, 2))
    return dx + dy


def V_torch(rgb):
    """Vignetting: centre luma minus border luma."""
    y = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    h, w = y.shape[1], y.shape[2]
    ctr = y[:, h // 4:3 * h // 4, w // 4:3 * w // 4].mean(dim=(1, 2))
    m = torch.ones_like(y); m[:, h // 4:3 * h // 4, w // 4:3 * w // 4] = 0
    bor = (y * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1)
    return ctr - bor


def G_torch(rgb):
    """Green-magenta only via the green channel mean (deliberately redundant
    with the existing tint axis -> the rule should flag it as low-chi)."""
    return rgb[:, 1].mean(dim=(1, 2))


NEW_METRICS = {"E": E_torch, "V": V_torch, "G": G_torch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="runs/probe_data")
    ap.add_argument("--n-images", type=int, default=30)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--partner", default="S", help="metric each new one is co-trained with")
    ap.add_argument("--normalized-margin", type=float, default=0.5)
    ap.add_argument("--out", default="runs/prospective_predictions.json")
    ap.add_argument("--score", default=None, help="score sealed predictions against results")
    args = ap.parse_args()

    if args.score:
        seal = json.loads(Path(args.score).read_text())
        print("=== scoring sealed predictions ===")
        print(f"sealed at {seal['sealed_at']}  (hash {seal['hash'][:12]})")
        ok = 0
        for k, p in seal["predictions"].items():
            tag = f"{p['metric']}{p['partner']}_d{p['demand']}"
            res = Path(f"runs/pros_{tag}_eval/results.json")
            if not res.exists():
                print(f"  {k}: prediction={p['feasible']}  actual=NOT RUN"); continue
            rows = json.loads(res.read_text())
            want = seal["names"][p["metric"]]
            sub = [r for r in rows if r["slider"] == want]
            own = float(np.mean([r["own_range"] for r in sub])) if sub else 0.0
            actual = own > 0.05
            hit = actual == p["feasible"]
            ok += hit
            print(f"  {k}: predicted={p['feasible']!s:5s} actual={actual!s:5s} "
                  f"own={own:.4f}  {'✓' if hit else '✗'}")
        print(f"prospective accuracy: {ok}/{len(seal['predictions'])}")
        return

    import pandas as pd
    from diffusers import AutoencoderKL
    from sdxl_utils import sdxl_path
    from metric_jacobian import METRICS as SEEN
    device = "cuda"

    vae = AutoencoderKL.from_pretrained(sdxl_path(), subfolder="vae", variant="fp16",
                                        torch_dtype=torch.float32).to(device).eval()
    vae.requires_grad_(False)
    Wm, bm = load_map(device)
    df = pd.read_csv(Path(args.data_dir) / "manifest.csv").sample(
        args.n_images, random_state=1).to_dict("records")   # different sample than fitting

    # test cases chosen to span BOTH predicted classes, so the sealed set is
    # discriminative rather than uniformly optimistic:
    #   E/S  edge vs saturation      -> expected orthogonal, demand 0.5
    #   V/S  vignette vs saturation  -> expected orthogonal, demand 0.5
    #   G/T  green-mean vs tint      -> G is literally a term of T ((R+B)/2 - G)
    #                                   -> expected collinear, low chi
    #   E/S  at demand 2.0           -> unreachable target regardless of chi
    CASES = [("E", "S", 0.5), ("V", "S", 0.5), ("G", "T", 0.5), ("E", "S", 2.0)]
    partners = sorted({p for _, p, _ in CASES})
    allm = {**{p: SEEN[p] for p in partners}, **NEW_METRICS}
    vals = {k: [] for k in allm}
    grads = {k: [] for k in allm}
    for r in df:
        img = Image.open(r["image_path"]).convert("RGB").resize((args.size, args.size))
        px = (torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1)
              .permute(2, 0, 1)[None].to(device))
        with torch.no_grad():
            lat0 = vae.encode(px).latent_dist.mean * vae.config.scaling_factor
        for k, fn in allm.items():
            z = lat0.clone().requires_grad_(True)
            v = fn(latent_to_rgb(z, Wm, bm)).sum()
            g, = torch.autograd.grad(v, z)
            vals[k].append(float(v)); grads[k].append(g.flatten().float().cpu().numpy())

    s = {k: float(np.percentile(vals[k], 95) - np.percentile(vals[k], 5)) or 1e-9
         for k in allm}
    gbar = {k: np.stack(grads[k]).mean(0) / s[k] for k in allm}

    preds = {}
    for k, partner, demand in CASES:
        gp = gbar[partner]
        coef = float(gbar[k] @ gp / (gp @ gp + 1e-12))
        resid = gbar[k] - coef * gp
        chi = float(np.linalg.norm(resid) / (np.linalg.norm(gbar[k]) + 1e-12))
        feasible = bool(demand <= 1.0 and chi >= 0.2)
        preds[f"{k}|{partner}|d{demand}"] = dict(
            metric=k, partner=partner, chi=chi, demand=demand,
            natural_spread=s[k], margin=demand * s[k], feasible=feasible,
            predicted_drift=float((1 - chi) * demand))

    payload = dict(
        sealed_at=datetime.now().isoformat(timespec="seconds"),
        rule="feasible iff (m_k/s_k <= 1) and (chi_k >= 0.2); frozen before training",
        cases=[list(c) for c in CASES],
        names={"E": "edge", "V": "vignette", "G": "greenmean"},
        predictions=preds)
    payload["hash"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()
    Path(args.out).write_text(json.dumps(payload, indent=2))

    print("=== SEALED PROSPECTIVE PREDICTIONS (before any training) ===")
    print(f"rule: {payload['rule']}")
    print(f"{'metric':8s} {'chi':>7s} {'demand':>8s} {'spread':>10s} {'PREDICT':>9s} {'exp.drift':>10s}")
    for k, p in preds.items():
        print(f"{k:14s} {p[chr(39)+chr(39)] if False else p['chi']:7.3f} {p['demand']:8.2f} {p['natural_spread']:10.4f} "
              f"{'FEASIBLE' if p['feasible'] else 'INFEASIBLE':>9s} {p['predicted_drift']:10.3f}")
    print(f"\nsealed -> {args.out}  (hash {payload['hash'][:12]})")


if __name__ == "__main__":
    main()
