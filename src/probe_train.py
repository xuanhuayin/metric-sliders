"""Train the alpha-conditioned lighting adapter on the probe dataset.

Base SDXL is frozen; only the adapter is trained with the standard epsilon
denoising loss. The prompt is the NEUTRAL content (no lighting words); the target
image's lighting is fed as scalar alpha = normalized(K), forcing the adapter to
encode lighting in alpha."""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import StableDiffusionXLPipeline

from probe_adapter import (select_injection_modules, probe_channel_dims,
                           AlphaResidualAdapter, AdapterHookManager)
from sdxl_utils import sdxl_path

CACHE = "/root/autodl-tmp/hf-cache"
MODEL = sdxl_path()

# strip trailing lighting clause ("..., in <lighting>") -> neutral content prompt
def neutralize(prompt, lighting):
    return prompt.replace(f", {lighting}", "").strip()


def encode_prompt(pipe, prompts, device):
    """SDXL dual text-encoder prompt encoding -> (prompt_embeds, pooled)."""
    embeds_list = []
    for tok, enc in ((pipe.tokenizer, pipe.text_encoder),
                     (pipe.tokenizer_2, pipe.text_encoder_2)):
        ids = tok(prompts, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(device)
        out = enc(ids, output_hidden_states=True)
        pooled = out[0]                       # last text_encoder's pooled is used
        embeds_list.append(out.hidden_states[-2])
    prompt_embeds = torch.cat(embeds_list, dim=-1)
    return prompt_embeds, pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="runs/probe_data")
    ap.add_argument("--out-dir", default="runs/probe_adapter")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--high-t-frac", type=float, default=0.5,
                    help="fraction of steps drawn from high-noise timesteps (forces alpha "
                         "to carry brightness instead of leaking from the noised latent)")
    ap.add_argument("--mode", default="film", choices=["film", "bias"])
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device, dtype = "cuda", torch.float32   # fp32 for stable adapter training on 32GB

    # ---- load & freeze SDXL ----
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL, torch_dtype=dtype, variant="fp16", cache_dir=CACHE, use_safetensors=True)
    pipe.to(device)
    unet, vae = pipe.unet, pipe.vae
    for m in (unet, vae, pipe.text_encoder, pipe.text_encoder_2):
        m.requires_grad_(False); m.eval()
    sched = pipe.scheduler

    # ---- build adapter ----
    modules = select_injection_modules(unet)
    dims = probe_channel_dims(unet, modules, device, dtype)
    print("injection points:", [(n, d) for (n, _), d in zip(modules, dims)])
    adapter = AlphaResidualAdapter(dims, mode=args.mode).to(device)
    print("adapter params:", adapter.num_params(), "mode:", args.mode)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr)

    # ---- data + alpha normalization from K ----
    df = pd.read_csv(Path(args.data_dir) / "manifest.csv")
    kmin, kmax = df["K"].quantile(0.02), df["K"].quantile(0.98)
    def k_to_alpha(k):   # -> [-1, 1]
        return float(np.clip(2 * (k - kmin) / (kmax - kmin) - 1, -1, 1))
    (out / "alpha_norm.json").write_text(json.dumps({"kmin": float(kmin), "kmax": float(kmax)}))

    # SDXL micro-conditioning (fixed square)
    add_time = torch.tensor([[args.size, args.size, 0, 0, args.size, args.size]],
                            device=device, dtype=dtype)

    hooks = AdapterHookManager(adapter, modules)
    rows = df.to_dict("records")
    rng = np.random.default_rng(0)
    losses = []
    with hooks:
        for step in range(1, args.steps + 1):
            batch = rng.choice(len(rows), size=args.batch, replace=False)
            imgs, prompts, alphas = [], [], []
            for bi in batch:
                r = rows[bi]
                img = Image.open(r["image_path"]).convert("RGB").resize((args.size, args.size))
                imgs.append(torch.from_numpy(np.asarray(img, np.float32) / 127.5 - 1).permute(2, 0, 1))
                prompts.append(neutralize(r["prompt"], r["lighting"]))
                alphas.append(k_to_alpha(r["K"]))
            px = torch.stack(imgs).to(device, dtype)
            alpha = torch.tensor(alphas, device=device, dtype=dtype).unsqueeze(1)  # (B,1)

            with torch.no_grad():
                lat = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
                pe, pooled = encode_prompt(pipe, prompts, device)
            noise = torch.randn_like(lat)
            T = sched.config.num_train_timesteps
            if rng.random() < args.high_t_frac:
                t = torch.randint(int(0.6 * T), T, (px.shape[0],), device=device)   # high noise
            else:
                t = torch.randint(0, T, (px.shape[0],), device=device)
            noisy = sched.add_noise(lat, noise, t)

            hooks.set_alpha(alpha)
            pred = unet(noisy, t, encoder_hidden_states=pe,
                        added_cond_kwargs={"text_embeds": pooled,
                                           "time_ids": add_time.repeat(px.shape[0], 1)}).sample
            loss = F.mse_loss(pred, noise)

            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
            if step % args.log_every == 0:
                g = [round(float(torch.tanh(x)), 3) for x in adapter.gates.detach().cpu()]
                print(f"step {step}/{args.steps}  loss {np.mean(losses[-args.log_every:]):.4f}  gates {g}")
            if step % args.save_every == 0 or step == args.steps:
                torch.save({"adapter": adapter.state_dict(), "dims": dims, "mode": args.mode,
                            "module_names": [n for n, _ in modules]}, out / "adapter.pt")
    print("done ->", out / "adapter.pt")


if __name__ == "__main__":
    main()
