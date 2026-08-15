"""Joint mutual-exclusion training of N metric-grounded sliders (K/S/W).
Each slider must move ITS metric proportionally to alpha while ALL other
sliders' metrics stay put. Frozen SDXL, autocast recipe."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import StableDiffusionXLPipeline, StableDiffusionPipeline

from joint_slider import inject_multi_lora, MultiSliderScale
from probe_train import encode_prompt, neutralize
from metric_ground import (load_map, latent_to_rgb, K_torch, S_torch, W_torch,
                           C_torch, Y_torch, T_torch, L_torch)
from sdxl_utils import sdxl_path, sd15_path
from prospective_predict import (E_torch as E_torch_j, V_torch as V_torch_j,
                                 G_torch as G_torch_j)
from learned_metric import A_torch as A_torch_j

BRIGHT = "brightly lit, bright, high exposure, luminous"
DARK = "dimly lit, dark, low exposure, shadowy"
SAT_HI = "vivid saturated colors, colorful, vibrant"
SAT_LO = "desaturated, muted colors, washed out"
WARM = "warm golden tones, amber warm light"
COOL = "cold blue tones, cool bluish light"

CON_HI = "high contrast, punchy deep shadows and crisp bright highlights"
CON_LO = "low contrast, flat even lighting, faded soft tones"

LIGHT_R = "lit from the right, light source on the right, shadows falling to the left"
LIGHT_L = "lit from the left, light source on the left, shadows falling to the right"

TINT_HI = "magenta pink color cast"
TINT_LO = "greenish color cast"
# --- held-out metrics for the sealed prospective test (prospective_predict.py) ---
EDGE_HI = "sharp, crisp, highly detailed, fine texture"
EDGE_LO = "soft focus, blurry, out of focus, smooth"
VIGN_HI = "strong vignette, dark corners, spotlight on the centre"
VIGN_LO = "flat even illumination, no vignette"
GREEN_HI = "green colour cast"
GREEN_LO = "magenta colour cast"

SLIDER_DEFS = {
    "K": dict(hi=BRIGHT, lo=DARK, margin=0.15, cb=True,  metric=K_torch),
    "S": dict(hi=SAT_HI, lo=SAT_LO, margin=0.10, cb=False, metric=S_torch),
    # warmth margin raised 0.08->0.12: v1 failed with the effect term crushed by
    # the stillness constraints (R-B has a narrow natural range)
    "W": dict(hi=WARM,  lo=COOL,   margin=0.12, cb=False, metric=W_torch),
    "C": dict(hi=CON_HI, lo=CON_LO, margin=0.06, cb=False, metric=C_torch),
    # orthogonal basis {Y,C,W,T}: linearly independent statistics -> feasible
    # mutual exclusion by construction (no cb needed; O1/O2 stillness covers it)
    "Y": dict(hi=BRIGHT, lo=DARK, margin=0.12, cb=False, metric=Y_torch),
    "T": dict(hi=TINT_HI, lo=TINT_LO, margin=0.08, cb=False, metric=T_torch),
    # held-out metrics (margins are set from their natural spread at run time)
    "E": dict(hi=EDGE_HI, lo=EDGE_LO, margin=0.04, cb=False, metric=E_torch_j),
    "V": dict(hi=VIGN_HI, lo=VIGN_LO, margin=0.07, cb=False, metric=V_torch_j),
    "G": dict(hi=GREEN_HI, lo=GREEN_LO, margin=0.13, cb=False, metric=G_torch_j),
    # lighting direction: the attribute a post-hoc operator cannot honestly fake
    "L": dict(hi=LIGHT_R, lo=LIGHT_L, margin=0.02, cb=False, metric=L_torch),
    # learned (CLIP) metric — tests whether standardisation generalises
    "A": dict(hi="beautiful professional photograph, masterpiece",
              lo="ugly amateur snapshot, poor quality",
              margin=0.02, cb=False, metric=A_torch_j),
}


def channel_balance(rgb):
    y = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])[:, None]
    return (rgb - y).mean(dim=(2, 3))                # (B,3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sdxl", choices=["sdxl", "sd15"])
    ap.add_argument("--data-dir", default="runs/probe_data")
    ap.add_argument("--out-dir", default="runs/joint")
    ap.add_argument("--sliders", default="K,S", help="comma list from K,S,W")
    ap.add_argument("--margins", default=None, help="override margins, comma list")
    ap.add_argument("--loss-mode", default="raw",
                    choices=["raw", "norm", "precond", "invgrad"],
                    help="raw     : original effect+still with hand-set units (refuted)\n"
                         "norm    : metric-space tracking in normalised units (scale-invariant)\n"
                         "precond : Gauss-Newton whitening by the metric Gram matrix\n"
                         "invgrad : inverse-gradient-norm loss balancing (GradNorm-style baseline)")
    ap.add_argument("--metric-maps", default=None,
                    help="runs/metric_maps.npz from metric_readout.py: a separate "
                         "latent->RGB map per metric, fitted against that metric's "
                         "own error instead of overall RGB error. Omit to use the "
                         "single shared map (the original behaviour).")
    ap.add_argument("--jacobian", default="runs/mj_base.json",
                    help="normalised metric-Jacobian analysis (scales + Gram)")
    ap.add_argument("--gn-lambda", type=float, default=0.05,
                    help="ridge for the Gram inverse in precond mode")
    ap.add_argument("--normalized-margin", type=float, default=None,
                    help="set every margin to c * s_k (the metric's own natural spread), "
                         "making the requested target commensurate across metrics. "
                         "Hand-set raw margins asked tint to move 20x its natural range.")
    ap.add_argument("--metric-scales", default=None,
                    help="faithful metric rescaling M_k -> c*M_k with m_k -> c*m_k "
                         "(semantics unchanged). Comma list aligned with --sliders, "
                         "e.g. '1,91.8'. Tests whether the sensitivity law is just "
                         "a loss-scaling artifact.")
    ap.add_argument("--seed", type=int, default=0, help="training seed")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--eta", type=float, default=4.0)
    ap.add_argument("--lambda-score", type=float, default=1.0,
                    help="weight on the text score-anchor term. 0 removes it "
                         "entirely, which is not the same as --eta 0 (that keeps "
                         "the term but points it at the neutral prediction).")
    ap.add_argument("--lambda-effect", type=float, default=4.0)
    ap.add_argument("--lambda-still", type=float, default=4.0)
    ap.add_argument("--lambda-cb", type=float, default=6.0)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--save-every", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    keys = [k.strip() for k in args.sliders.split(",")]
    defs = {k: dict(SLIDER_DEFS[k]) for k in keys}
    if args.margins:
        for k, m in zip(keys, args.margins.split(",")):
            defs[k]["margin"] = float(m)
    if args.metric_scales:
        for k, s in zip(keys, args.metric_scales.split(",")):
            c = float(s)
            if c == 1.0:
                continue
            base_fn = defs[k]["metric"]
            defs[k]["metric"] = (lambda rgb, f=base_fn, cc=c: cc * f(rgb))
            defs[k]["margin"] = c * defs[k]["margin"]   # same semantic target
        print("metric scales:", dict(zip(keys, args.metric_scales.split(","))))
    print("sliders:", {k: defs[k]["margin"] for k in keys})

    if args.model == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(
            sdxl_path(), torch_dtype=torch.float32, variant="fp16", use_safetensors=True).to(device)
        encoders = (pipe.text_encoder, pipe.text_encoder_2)
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            sd15_path(), torch_dtype=torch.float32, variant="fp16", use_safetensors=True,
            safety_checker=None, requires_safety_checker=False).to(device)
        encoders = (pipe.text_encoder,)
        args.size = min(args.size, 512)                       # SD1.5 native resolution
    unet, vae, sched = pipe.unet, pipe.vae, pipe.scheduler
    for m in (unet, vae, *encoders):
        m.requires_grad_(False); m.eval()

    mods = inject_multi_lora(unet, n=len(keys), rank=args.rank)
    slider = MultiSliderScale(mods)
    params = slider.trainable_parameters()
    for p in params:
        p.requires_grad_(True); p.data = p.data.float()
    print(f"multi-LoRA modules: {len(mods)}, trainable: {sum(p.numel() for p in params)}")
    opt = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda")

    map_path = ("runs/latent_rgb_map.npz" if args.model == "sdxl"
                else f"runs/latent_rgb_map_{args.model}.npz")
    Wm, bm = load_map(device, map_path)

    # Per-metric readouts. The shared map is fitted to minimise overall RGB
    # error, which leaves it inaccurate along directions that matter to a
    # specific metric -- warmth and tint are differences between channels, and
    # the RGB-optimal map is wrong there by more than their natural spread.
    # metric_readout.py refits the same 4x3 architecture per metric against that
    # metric's own error; loading them here changes nothing else about training.
    per_map = {}
    if args.metric_maps:
        z = np.load(args.metric_maps)
        for k in z.files:
            if k.startswith("W_"):
                m = k[2:]
                per_map[m] = (torch.tensor(z[f"W_{m}"], device=device),
                              torch.tensor(z[f"b_{m}"], device=device))
        print(f"per-metric readouts loaded for: {sorted(per_map)}")

    def rgb_for(x0, k):
        """RGB preview used to read metric k (its own map when available)."""
        W, b = per_map.get(k, (Wm, bm))
        return latent_to_rgb(x0, W, b)

    acp = sched.alphas_cumprod.to(device)
    sigmas_full = ((1 - acp) / acp).sqrt()

    def x0_from(x_t, e, t):
        """x0_pred under the scheduler's own add_noise convention."""
        if args.model == "sdxl":      # EulerDiscrete (VE): x_t = x0 + sigma*eps
            return x_t.float() - sigmas_full[t].view(-1, 1, 1, 1).float() * e.float()
        a = acp[t].view(-1, 1, 1, 1).float()   # PNDM/DDPM (VP): x_t = sqrt(a)x0 + sqrt(1-a)eps
        return (x_t.float() - (1 - a).sqrt() * e.float()) / a.sqrt()

    df = pd.read_csv(Path(args.data_dir) / "manifest.csv").to_dict("records")
    add_time = torch.tensor([[args.size, args.size, 0, 0, args.size, args.size]],
                            device=device, dtype=torch.float32)
    rng = np.random.default_rng(args.seed)

    # ---- metric-space control geometry (scales s_k and Gram matrix) ----
    Sc = np.ones(len(keys)); Ginv = np.eye(len(keys))
    if args.loss_mode != "raw":
        mj = json.loads(Path(args.jacobian).read_text())
        Sc = np.array([mj["scales"][k] for k in keys])
        idx = [mj["keys"].index(k) for k in keys]
        # The Gram is only consulted by the preconditioned and inverse-gradient
        # modes. It is also fixed at the size of the metric set that produced the
        # Jacobian file, so a metric appended to that file later (lighting
        # direction was) has a scale but no Gram row. Read it only when a mode
        # that needs it is actually selected.
        gram = np.array(mj.get("gram", []))
        if args.loss_mode in ("precond", "invgrad"):
            if max(idx) >= gram.shape[0]:
                raise SystemExit(
                    f"--loss-mode {args.loss_mode} needs a Gram row for every "
                    f"slider, but {args.jacobian} only covers {gram.shape[0]} "
                    f"metrics. Re-run metric_jacobian.py to extend it.")
            G = gram[np.ix_(idx, idx)]
        else:
            G = np.eye(len(idx))
        G = G / (np.trace(G) / len(keys))              # unit-trace, keeps lr comparable
        Ginv = np.linalg.inv(G + args.gn_lambda * np.eye(len(keys)))
        if args.loss_mode == "invgrad":                # diagonal-only balancing baseline
            Ginv = np.diag(1.0 / np.clip(np.diag(G), 1e-8, None))
        print(f"loss-mode={args.loss_mode}  scales={dict(zip(keys, Sc.round(4)))}")
        print(f"  weighting matrix diag={np.diag(Ginv).round(3)}")
        if args.normalized_margin is not None:
            for j, k in enumerate(keys):
                defs[k]["margin"] = args.normalized_margin * float(Sc[j])
            print(f"  normalized margins (c={args.normalized_margin}): "
                  f"{ {k: round(defs[k]['margin'], 5) for k in keys} }")
    Sc_t = torch.tensor(Sc, device=device, dtype=torch.float32)
    Ginv_t = torch.tensor(Ginv, device=device, dtype=torch.float32)

    def eps(x, t, prompts):
        if args.model == "sdxl":
            pe, pooled = encode_prompt(pipe, prompts, device)
            cond = dict(added_cond_kwargs={"text_embeds": pooled,
                                           "time_ids": add_time.repeat(len(prompts), 1)})
        else:
            ids = pipe.tokenizer(prompts, padding="max_length",
                                 max_length=pipe.tokenizer.model_max_length,
                                 truncation=True, return_tensors="pt").input_ids.to(device)
            pe = pipe.text_encoder(ids)[0]
            cond = {}
        with torch.autocast("cuda", torch.float16):
            return unet(x, t, encoder_hidden_states=pe, **cond).sample

    hist = {k: [] for k in keys}
    for step in range(1, args.steps + 1):
        r = df[int(rng.integers(len(df)))]
        img = Image.open(r["image_path"]).convert("RGB").resize((args.size, args.size))
        px = (torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1)
              .permute(2, 0, 1)[None].to(device))
        cn = [neutralize(r["prompt"], r["lighting"])]

        with torch.no_grad():
            lat = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
            t = torch.randint(0, sched.config.num_train_timesteps, (1,), device=device)
            x_t = sched.add_noise(lat, torch.randn_like(lat), t)
            slider.zero()
            e_neu = eps(x_t, t, cn)
            dirs = {k: eps(x_t, t, [cn[0] + ", " + defs[k]["hi"]])
                       - eps(x_t, t, [cn[0] + ", " + defs[k]["lo"]]) for k in keys}
            x0_neu = x0_from(x_t, e_neu, t)
            base = {k: defs[k]["metric"](rgb_for(x0_neu, k)) for k in keys}
            cb_base = channel_balance(latent_to_rgb(x0_neu, Wm, bm))

        opt.zero_grad()
        for i, k in enumerate(keys):
            u = float(rng.uniform(0.3, 1.0))
            total = 0.0
            for sign in (+1.0, -1.0):
                slider.zero(); slider.set(i, sign * u)
                e = eps(x_t, t, cn)
                score = F.mse_loss(e.float(), (e_neu + sign * u * args.eta * dirs[k]).float())
                x0_e = x0_from(x_t, e, t)
                rgb = latent_to_rgb(x0_e, Wm, bm)      # shared map: channel balance

                if args.loss_mode == "raw":
                    eff = (defs[k]["metric"](rgb_for(x0_e, k)) - base[k]
                           - sign * defs[k]["margin"] * u).abs().mean()
                    still = sum((defs[o]["metric"](rgb_for(x0_e, o)) - base[o]).abs().mean()
                                for o in keys if o != k)
                    l = args.lambda_score * score + args.lambda_effect * eff + args.lambda_still * still
                else:
                    # unified metric-space tracking: residual r = (dM - delta)/s,
                    # where delta is m_k*alpha on the driven metric and 0 elsewhere.
                    dM = torch.stack([(defs[o]["metric"](rgb_for(x0_e, o)) - base[o]).mean()
                                      for o in keys])
                    delta = torch.zeros_like(dM)
                    delta[i] = sign * defs[k]["margin"] * u
                    r = (dM - delta) / Sc_t                       # scale-invariant
                    if args.loss_mode == "norm":
                        l = args.lambda_score * score + args.lambda_effect * (r ** 2).sum()
                    else:                                          # precond / invgrad
                        l = args.lambda_score * score + args.lambda_effect * (r @ Ginv_t @ r)
                    eff = r[i].abs()
                    still = r[torch.arange(len(keys)) != i].abs().sum()
                if defs[k]["cb"]:
                    l = l + args.lambda_cb * (channel_balance(rgb) - cb_base).abs().mean()
                total = total + l
            slider.zero()
            scaler.scale(total).backward()          # free graph per slider
            hist[k].append(float(total))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update()

        if step % args.log_every == 0:
            msg = "  ".join(f"L_{k} {np.mean(hist[k][-args.log_every:]):.4f}" for k in keys)
            print(f"step {step}/{args.steps}  {msg}")
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"lora": slider.state_dict(), "rank": args.rank,
                        "n": len(keys), "sliders": keys, "model": args.model},
                       out / "joint.pt")
    print("done ->", out / "joint.pt")


if __name__ == "__main__":
    main()
