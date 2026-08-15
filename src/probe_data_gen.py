"""Build the single-attribute (lighting) probe dataset with SDXL.

For each (neutral content) x (lighting modifier) x (seed) we generate an image and
measure its objective lighting key K. At TRAIN time the lighting words are stripped
from the prompt and the lighting is carried only by a scalar alpha = normalized(K),
so the adapter is forced to encode lighting in alpha (clean self-supervision)."""
import argparse, csv, json
from pathlib import Path
import torch
from diffusers import StableDiffusionXLPipeline
from attribute_metrics import key_scalar, key_stats
from sdxl_utils import sdxl_path

CACHE = "/root/autodl-tmp/hf-cache"

# neutral content prompts (no lighting words)
CONTENTS = [
    "a portrait of a woman", "a portrait of an old man", "a portrait of a young man",
    "a cat sitting on a chair", "a bowl of fruit on a table", "a perfume bottle on a table",
    "a woman standing in a street", "a man walking in a city", "a red bicycle by a wall",
    "a coffee cup on a desk", "a vase of flowers", "a leather bag on a chair",
    "a bedroom interior", "a kitchen interior", "a mountain landscape",
]
# lighting modifiers spanning dark -> bright (only used to CREATE varied-K images)
LIGHTING = [
    "in extremely dark low-key lighting, deep shadows",
    "in dim moody lighting",
    "in soft muted indoor lighting",
    "in neutral natural daylight",
    "in bright high-key lighting",
    "in brilliant bright airy overexposed lighting",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs/probe_data")
    ap.add_argument("--model", default=sdxl_path())
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--content-limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir); (out / "images").mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"

    pipe = StableDiffusionXLPipeline.from_pretrained(
        args.model, torch_dtype=torch.float16, variant="fp16",
        cache_dir=CACHE, use_safetensors=True,
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)

    contents = CONTENTS[: args.content_limit] if args.content_limit else CONTENTS
    seeds = list(range(args.seeds))
    fields = ["image_path", "content", "content_idx", "light_idx", "lighting", "seed",
              "prompt", "mean_luma", "dark_frac", "bright_frac", "contrast", "K"]
    write_header = not (args.resume and manifest.exists())
    with manifest.open("a" if args.resume else "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        n = 0
        for ci, content in enumerate(contents):
            for li, light in enumerate(LIGHTING):
                for seed in seeds:
                    fn = f"c{ci:02d}_l{li}_s{seed}.png"
                    p = out / "images" / fn
                    if args.resume and p.exists():
                        continue
                    prompt = f"{content}, {light}"
                    g = torch.Generator("cuda").manual_seed(seed)
                    img = pipe(prompt, height=args.size, width=args.size,
                               num_inference_steps=args.steps, generator=g).images[0]
                    img.save(p)
                    st = key_stats(img)
                    w.writerow({"image_path": str(p), "content": content, "content_idx": ci,
                                "light_idx": li, "lighting": light, "seed": seed, "prompt": prompt,
                                **st, "K": key_scalar(img)})
                    f.flush(); n += 1
                    if n % 20 == 0:
                        print(f"generated {n} images")
    print(f"done, {n} new images -> {manifest}")


if __name__ == "__main__":
    main()
