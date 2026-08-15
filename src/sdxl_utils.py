"""Resolve local model dirs (we download fp16 subsets, so loading by repo-id
triggers incomplete-snapshot errors; load from local dirs instead).

Set MS_CACHE to point at your own HuggingFace cache; it defaults to the standard
hub location. MS_TORCH_CACHE does the same for torch.hub (DINOv2)."""
import glob
import os

CACHE = os.environ.get(
    "MS_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
TORCH_CACHE = os.environ.get(
    "MS_TORCH_CACHE", os.path.expanduser("~/.cache/torch"))


def _snapshot(repo, what):
    dirs = glob.glob(os.path.join(CACHE, f"models--{repo}", "snapshots", "*/"))
    if not dirs:
        raise FileNotFoundError(
            f"{what} snapshot not found under {CACHE}. Download it first, or "
            f"point MS_CACHE at the cache that holds it.")
    return dirs[0]


def sdxl_path():
    return _snapshot("stabilityai--stable-diffusion-xl-base-1.0", "SDXL")


def sd15_path():
    return os.path.join(CACHE, "sd15-local")


def flux_path():
    return _snapshot("black-forest-labs--FLUX.1-dev", "FLUX")
