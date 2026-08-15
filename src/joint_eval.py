"""Cross-effect matrix evaluation for jointly-trained sliders (paper Tab.3).
For each slider: sweep alpha (optionally over multiple seeds), measure its OWN
metric (should move), every OTHER slider's metric (should stay flat), and DINO.
Builds per-slider montages. Works for 2- or 3-slider checkpoints."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.stats import spearmanr
from diffusers import StableDiffusionXLPipeline, StableDiffusionPipeline

from joint_slider import inject_multi_lora, MultiSliderScale
from probe_eval import dino_embedder, EVAL_CONTENTS
from attribute_metrics import (key_scalar, sat_scalar, warm_scalar, contrast_scalar,
                               luma_scalar, tint_scalar, edge_scalar,
                               vignette_scalar, green_scalar, aesthetic_scalar,
                               light_dir_scalar)
from sdxl_utils import sdxl_path, sd15_path

NAMES = {"K": "brightness", "S": "saturation", "W": "warmth", "C": "contrast",
         "Y": "luma", "T": "tint", "L": "lightdir", "E": "edge", "V": "vignette", "G": "greenmean", "A": "aesthetic"}
SCALARS = {"K": key_scalar, "S": sat_scalar, "W": warm_scalar, "C": contrast_scalar,
           "Y": luma_scalar, "T": tint_scalar, "L": light_dir_scalar, "E": edge_scalar,
           "V": vignette_scalar, "G": green_scalar, "A": aesthetic_scalar}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/joint/joint.pt")
    ap.add_argument("--out-dir", default="runs/joint_eval")
    ap.add_argument("--alpha-max", type=float, default=0.35)
    ap.add_argument("--n-alpha", type=int, default=7)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seeds", default="0", help="comma list of seeds")
    ap.add_argument("--contents", type=int, default=3)
    ap.add_argument("--tag", default="", help="suffix for gallery montage filenames")
    ap.add_argument("--matched-alpha", default=None,
                    help="runs/matched_alpha.json. When given, --alpha-max is a "
                         "FRACTION of each knob's own calibrated scale, so all "
                         "knobs are compared at the same effect size in natural-"
                         "spread units rather than at one shared LoRA scale.")
    ap.add_argument("--drift-keys", default=None,
                    help="measure drift over these metrics regardless of ckpt sliders "
                         "(e.g. K,S for single-slider baselines)")
    args = ap.parse_args()
    out = Path(args.out_dir); (out / "img").mkdir(parents=True, exist_ok=True)
    device = "cuda"
    seeds = [int(s) for s in args.seeds.split(",")]

    ck = torch.load(args.ckpt, map_location=device)
    model = ck.get("model", "sdxl")
    if model == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(
            sdxl_path(), torch_dtype=torch.float16, variant="fp16", use_safetensors=True).to(device)
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            sd15_path(), torch_dtype=torch.float16, variant="fp16", use_safetensors=True,
            safety_checker=None, requires_safety_checker=False).to(device)
        args.size = min(args.size, 512)
    pipe.set_progress_bar_config(disable=True)
    keys = ck.get("sliders", ["K", "S"][: ck["n"]])
    mods = inject_multi_lora(pipe.unet, n=ck["n"], rank=ck["rank"])
    slider = MultiSliderScale(mods); slider.load_state_dict(ck["lora"])
    for m in mods:
        m.half()
    dino = dino_embedder(device)

    def gen(prompt, idx, alpha, seed, tag):
        slider.zero(); slider.set(idx, alpha)
        g = torch.Generator(device).manual_seed(seed)
        img = pipe(prompt, height=args.size, width=args.size,
                   num_inference_steps=args.steps, generator=g).images[0]
        slider.zero()
        img.save(out / "img" / f"{tag}.png")
        return img

    alphas = np.linspace(-args.alpha_max, args.alpha_max, args.n_alpha)
    contents = EVAL_CONTENTS[: args.contents]
    matched = None
    if args.matched_alpha:
        matched = json.loads(Path(args.matched_alpha).read_text())["alpha"]
        miss = [k for k in keys if k not in matched]
        if miss:
            raise SystemExit(f"matched-alpha file lacks knobs {miss}")
        print("matched scales:", {k: matched[k] for k in keys})
    mkeys = ([d.strip() for d in args.drift_keys.split(",")] if args.drift_keys else keys)
    rows = []
    for i, k in enumerate(keys):
        for ci, content in enumerate(contents):
            for seed in seeds:
                sc = matched[k] if matched else 1.0     # alphas are fractions
                imgs = [gen(content, i, a * sc, seed, f"s{i}_c{ci}_sd{seed}_{a:+.2f}")
                        for a in alphas]
                vals = {kk: [SCALARS[kk](im) for im in imgs]
                        for kk in sorted(set(mkeys) | set(keys))}
                emb = [dino(im) for im in imgs]
                dv = float(np.mean([emb[a] @ emb[b] for a in range(len(emb))
                                    for b in range(a + 1, len(emb))]))
                own = vals[k]
                drifts = {kk: max(vals[kk]) - min(vals[kk]) for kk in mkeys if kk != k}
                rows.append(dict(
                    slider=NAMES[k], content=content, seed=seed,
                    own_range=max(own) - min(own),
                    other_drift_max=max(drifts.values()) if drifts else 0.0, drifts=drifts,
                    own_spearman=float(spearmanr(alphas, own).statistic), dino=dv,
                    vals={kk: [round(v, 3) for v in vals[kk]] for kk in vals}))
                r = rows[-1]
                print(f"[{NAMES[k]:10s}|{content[:20]:20s}|sd{seed}] own={r['own_range']:.3f} "
                      f"other_max={r['other_drift_max']:.3f} rho={r['own_spearman']:+.2f} "
                      f"DINO={dv:.3f}")

    (out / "results.json").write_text(json.dumps(rows, indent=2))
    print("\n===== CROSS-EFFECT MATRIX (paper Tab.3) =====")
    print(f"{'slider':12s} {'own-range':>10s} {'other-drift':>12s} {'rho':>6s} {'DINO':>6s}")
    for k in keys:
        sub = [r for r in rows if r["slider"] == NAMES[k]]
        print(f"{NAMES[k]:12s} {np.mean([r['own_range'] for r in sub]):10.3f} "
              f"{np.mean([r['other_drift_max'] for r in sub]):12.3f} "
              f"{np.mean([r['own_spearman'] for r in sub]):+6.2f} "
              f"{np.mean([r['dino'] for r in sub]):6.3f}")
    print("clean disentanglement = own-range >> other-drift for EVERY row")

    # montages (first seed only)
    sd0 = seeds[0]
    for i, k in enumerate(keys):
        cell, pad, labw, header = 185, 5, 90, 26
        W = labw + args.n_alpha * (cell + pad)
        H = header + len(contents) * (cell + pad + 15)
        c = Image.new("RGB", (W, H), (16, 16, 18)); d = ImageDraw.Draw(c)
        d.text((10, 7), f"JOINT {NAMES[k]} slider  alpha ±{args.alpha_max}", fill=(255, 255, 255))
        y = header
        for ci, content in enumerate(contents):
            d.text((4, y + cell // 2), content.split()[-1], fill=(120, 220, 120))
            for j, a in enumerate(alphas):
                p = out / "img" / f"s{i}_c{ci}_sd{sd0}_{a:+.2f}.png"
                if p.exists():
                    c.paste(Image.open(p).resize((cell, cell)), (labw + j * (cell + pad), y))
            y += cell + pad + 15
        c.save(f"gallery/joint_{NAMES[k]}{args.tag}.png")
        print("wrote", f"gallery/joint_{NAMES[k]}{args.tag}.png")


if __name__ == "__main__":
    main()
