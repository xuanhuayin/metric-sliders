"""A LEARNED, differentiable metric — the test of whether the standardisation
finding generalises beyond hand-written photometric statistics.

CLIP directional score on the same latent->RGB preview used by every other
metric:

    A(I) = cos( CLIP_img(resize(I)), CLIP_txt(prompt) )

This is exactly the family of signals that reward-tuning work optimises, so if
standardisation matters here too, the claim covers "metric-driven diffusion
control" rather than just photometric sliders.

The CLIP weights are the ones already cached locally (openai ViT-B-32-quickgelu).
"""
import torch
import torch.nn.functional as F

from sdxl_utils import CACHE

_CLIP = {"model": None, "txt": None, "mean": None, "std": None}
AESTHETIC_PROMPT = "a beautiful, professional, high quality photograph"


def _init(device, prompt=AESTHETIC_PROMPT):
    if _CLIP["model"] is not None:
        return
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai", cache_dir=CACHE)
    model = model.to(device).eval()
    model.requires_grad_(False)
    tok = open_clip.get_tokenizer("ViT-B-32-quickgelu")
    with torch.no_grad():
        t = model.encode_text(tok([prompt]).to(device)).float()
        t = t / t.norm(dim=-1, keepdim=True)
    _CLIP.update(model=model, txt=t,
                 mean=torch.tensor([0.48145466, 0.4578275, 0.40821073],
                                   device=device).view(1, 3, 1, 1),
                 std=torch.tensor([0.26862954, 0.26130258, 0.27577711],
                                  device=device).view(1, 3, 1, 1))


def A_torch(rgb):
    """rgb: (B,3,H,W) in [0,1] -> (B,) CLIP alignment score. Differentiable."""
    _init(rgb.device)
    x = F.interpolate(rgb, size=(224, 224), mode="bilinear", align_corners=False)
    x = (x - _CLIP["mean"]) / _CLIP["std"]
    f = _CLIP["model"].encode_image(x).float()
    f = f / f.norm(dim=-1, keepdim=True)
    return (f @ _CLIP["txt"].T).squeeze(-1)


if __name__ == "__main__":
    import numpy as np
    from PIL import Image
    from pathlib import Path
    dev = "cuda"
    ps = sorted(Path("runs/bigeval/img").glob("p00*_sd0_a0.png"))[:5]
    for p in ps:
        a = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255.0
        t = torch.from_numpy(a).permute(2, 0, 1)[None].to(dev)
        print(f"{p.name}  A={float(A_torch(t)):.4f}")
