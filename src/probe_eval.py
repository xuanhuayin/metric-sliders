"""Evaluate the lighting adapter: does scalar alpha give controllable, content-
preserving lighting control that beats prompt-level control?

For fixed contents:
  (A) adapter sweep: neutral prompt, alpha in [-1..1] -> measure K
  (B) prompt sweep : content + {dark..bright} lighting words -> measure K
Report Spearman(alpha,K), K dynamic range (adapter vs prompt), and DINO content
preservation across the sweep. Fill the decision gate."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.stats import spearmanr
from diffusers import StableDiffusionXLPipeline

from probe_adapter import (select_injection_modules, AlphaResidualAdapter, AdapterHookManager)
from probe_data_gen import LIGHTING
from attribute_metrics import key_scalar
from sdxl_utils import sdxl_path, CACHE, TORCH_CACHE

MODEL = sdxl_path()
# The first six are drawn from the training content list -- every slider was
# trained on these subjects, so numbers measured on them are in-distribution.
SEEN_CONTENTS = [
    "a portrait of a woman", "a portrait of an old man", "a cat sitting on a chair",
    "a perfume bottle on a table", "a woman standing in a street", "a bedroom interior",
]
# Genuinely held out: none of these subjects appear in probe_data_gen.CONTENTS,
# so they separate "the slider works" from "the slider memorised its training
# subjects". Appended (not inserted) so existing EVAL_CONTENTS[:n] slices in
# other scripts keep selecting exactly the prompts they selected before.
UNSEEN_CONTENTS = [
    "a golden retriever in a park", "a plate of pasta on a wooden table",
    "a lighthouse on a cliff", "a vintage car on a road",
    "a child holding a balloon", "a bookshelf in a library",
]
EVAL_CONTENTS = SEEN_CONTENTS + UNSEEN_CONTENTS


def dino_embedder(device):
    import os; os.environ.setdefault("TORCH_HOME", TORCH_CACHE)
    local = os.path.join(TORCH_CACHE, "hub", "facebookresearch_dinov2_main")
    src = ("local", local) if os.path.isdir(local) else ("github", "facebookresearch/dinov2")
    m = torch.hub.load(src[1], "dinov2_vits14", source=src[0],
                       pretrained=True).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    @torch.no_grad()
    def emb(pil):
        a = torch.from_numpy(np.asarray(pil.resize((224, 224)), np.float32) / 255.0)
        t = a.permute(2, 0, 1).unsqueeze(0).to(device)
        f = m((t - mean) / std)[0]
        return (f / f.norm()).cpu().numpy()
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="runs/probe_adapter/adapter.pt")
    ap.add_argument("--out-dir", default="runs/probe_eval")
    ap.add_argument("--n-alpha", type=int, default=7)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir); (out / "img").mkdir(parents=True, exist_ok=True)
    device = "cuda"

    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL, torch_dtype=torch.float16, variant="fp16", cache_dir=CACHE, use_safetensors=True).to(device)
    pipe.set_progress_bar_config(disable=True)

    ck = torch.load(args.adapter, map_location=device)
    adapter = AlphaResidualAdapter(ck["dims"], mode=ck.get("mode", "film")).to(device).half().eval()
    adapter.load_state_dict(ck["adapter"])
    modules = select_injection_modules(pipe.unet)
    dino = dino_embedder(device)

    def gen(prompt, alpha=None, tag=""):
        g = torch.Generator(device).manual_seed(args.seed)
        if alpha is None:
            img = pipe(prompt, height=args.size, width=args.size,
                       num_inference_steps=args.steps, generator=g).images[0]
        else:
            hm = AdapterHookManager(adapter, modules)
            hm.set_alpha(torch.tensor([[alpha]], device=device, dtype=torch.float16))
            with hm:
                img = pipe(prompt, height=args.size, width=args.size,
                           num_inference_steps=args.steps, generator=g).images[0]
        img.save(out / "img" / f"{tag}.png")
        return img

    alphas = np.linspace(-1, 1, args.n_alpha)
    rows = []
    for ci, content in enumerate(EVAL_CONTENTS):
        # (A) adapter sweep
        a_imgs = [gen(content, alpha=a, tag=f"c{ci}_ad_{a:+.2f}") for a in alphas]
        a_K = [key_scalar(im) for im in a_imgs]
        rho = spearmanr(alphas, a_K).statistic
        a_range = max(a_K) - min(a_K)
        a_emb = [dino(im) for im in a_imgs]
        a_dino = float(np.mean([a_emb[i] @ a_emb[j]
                                for i in range(len(a_emb)) for j in range(i + 1, len(a_emb))]))
        # (B) prompt sweep (dark..bright)
        p_imgs = [gen(f"{content}, {lt}", tag=f"c{ci}_pr_{li}") for li, lt in enumerate(LIGHTING)]
        p_K = [key_scalar(im) for im in p_imgs]
        p_range = max(p_K) - min(p_K)
        p_emb = [dino(im) for im in p_imgs]
        p_dino = float(np.mean([p_emb[i] @ p_emb[j]
                                for i in range(len(p_emb)) for j in range(i + 1, len(p_emb))]))
        rows.append(dict(content=content, adapter_spearman=rho, adapter_K_range=a_range,
                         prompt_K_range=p_range, adapter_dino=a_dino, prompt_dino=p_dino,
                         adapter_K=[round(k, 3) for k in a_K], prompt_K=[round(k, 3) for k in p_K]))
        print(f"[{content[:28]:28s}] rho={rho:+.2f}  Krange adapter={a_range:.3f} vs prompt={p_range:.3f}"
              f"  DINO adapter={a_dino:.3f} prompt={p_dino:.3f}")

    (out / "results.json").write_text(json.dumps(rows, indent=2))
    rho_m = np.mean([r["adapter_spearman"] for r in rows])
    ar = np.mean([r["adapter_K_range"] for r in rows])
    pr = np.mean([r["prompt_K_range"] for r in rows])
    ad = np.mean([r["adapter_dino"] for r in rows])
    print("\n===== PROBE VERDICT =====")
    print(f"mean Spearman(alpha,K) = {rho_m:+.3f}   (gate: >0.8 monotonic control)")
    print(f"mean K range  adapter={ar:.3f}  vs  prompt={pr:.3f}   (gate: adapter >= prompt)")
    print(f"mean content preservation (DINO across sweep) adapter={ad:.3f}")
    ok = (rho_m > 0.8) and (ar >= pr)
    print(f"==> {'GO: feature-space control validated' if ok else 'NOT MET: reconsider (diagnostic paper)'}")


if __name__ == "__main__":
    main()
