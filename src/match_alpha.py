"""Find, per knob, the LoRA scale that produces a MATCHED effect size.

Reading a cross-knob table at one shared alpha is not meaningful: the knobs are
driven 4x to 458x past their requested target, and by wildly different factors
(proxy_error.py explains why). At alpha=0.35 brightness sits just outside its
natural range while tint is pushed ~113 natural spreads out, so its "drift" is
measured at an operating point nobody would ever use.

So we calibrate empirically. For each knob we sweep a ladder, measure the true
decoded metric change, and solve for the alpha that moves the metric by exactly
TARGET_SPREADS natural spreads -- a visible but in-distribution edit, identical
in perceptual terms across knobs. The benchmark then uses each knob's own alpha.

Output: runs/matched_alpha.json  {knob: alpha}
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline

from joint_slider import inject_multi_lora, MultiSliderScale
from probe_eval import EVAL_CONTENTS
from joint_eval import SCALARS, NAMES
from sdxl_utils import sdxl_path

LADDER = [0.005, 0.01, 0.02, 0.04, 0.07, 0.12, 0.20, 0.35]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main5/joint.pt")
    ap.add_argument("--jacobian", default="runs/mj_base.json")
    ap.add_argument("--target-spreads", type=float, default=1.0,
                    help="requested |delta| in units of the metric's natural spread")
    ap.add_argument("--contents", type=int, default=4)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--out", default="runs/matched_alpha.json")
    args = ap.parse_args()
    device = "cuda"

    nat = json.loads(Path(args.jacobian).read_text())["scales"]
    ck = torch.load(args.ckpt, map_location=device)
    keys = ck["sliders"]
    pipe = StableDiffusionXLPipeline.from_pretrained(
        sdxl_path(), torch_dtype=torch.float16, variant="fp16",
        use_safetensors=True).to(device)
    pipe.set_progress_bar_config(disable=True)
    mods = inject_multi_lora(pipe.unet, n=ck["n"], rank=ck["rank"])
    slider = MultiSliderScale(mods); slider.load_state_dict(ck["lora"])
    for m in mods:
        m.half()

    contents = EVAL_CONTENTS[: args.contents]
    seeds = [int(s) for s in args.seeds.split(",")]

    def gen(prompt, idx, alpha, seed):
        slider.zero()
        if alpha != 0.0:
            slider.set(idx, alpha)
        g = torch.Generator(device).manual_seed(seed)
        img = pipe(prompt, height=args.size, width=args.size,
                   num_inference_steps=args.steps, generator=g).images[0]
        slider.zero()
        return img

    out, curves = {}, {}
    for i, k in enumerate(keys):
        tgt = args.target_spreads * nat[k]
        deltas = []
        for a in LADDER:
            ds = []
            for c in contents:
                for sd in seeds:
                    b = SCALARS[k](gen(c, i, 0.0, sd))
                    ds.append(SCALARS[k](gen(c, i, a, sd)) - b)
            deltas.append(float(np.mean(ds)))
            print(f"  {NAMES[k]:11s} alpha={a:.3f}  mean delta={deltas[-1]:+.4f} "
                  f"({deltas[-1]/nat[k]:+.1f} spreads)")
        d = np.array(deltas)
        # the response is monotone-ish in |alpha|; interpolate on the running max
        # so a non-monotone blip cannot produce a bogus root
        dm = np.maximum.accumulate(d)
        if dm[-1] < tgt:
            a_star = LADDER[-1]
            note = "target beyond the ladder, clipped to max"
        elif dm[0] >= tgt:
            a_star = LADDER[0]
            note = "target below the ladder, clipped to min"
        else:
            a_star = float(np.interp(tgt, dm, LADDER))
            note = "interpolated"
        out[k] = round(a_star, 4)
        curves[k] = dict(ladder=LADDER, deltas=deltas, natural_spread=nat[k],
                         target=tgt, alpha=out[k], note=note)
        print(f"  -> {NAMES[k]}: alpha={out[k]:.4f} for {args.target_spreads} "
              f"natural spreads ({note})\n")

    Path(args.out).write_text(json.dumps(dict(alpha=out, curves=curves), indent=2))
    print("matched alphas:", json.dumps(out))
    print(f"spread across knobs: {max(out.values())/min(out.values()):.0f}x  "
          "-- this is why one shared alpha cannot be read across knobs")


if __name__ == "__main__":
    main()
