"""Resolve local model dirs (we download fp16 subsets, so loading by repo-id
triggers incomplete-snapshot errors; load from local dirs instead)."""
import glob


def sdxl_path():
    dirs = glob.glob("/root/autodl-tmp/hf-cache/models--stabilityai--"
                     "stable-diffusion-xl-base-1.0/snapshots/*/")
    if not dirs:
        raise FileNotFoundError("SDXL snapshot not found under hf-cache")
    return dirs[0]


def sd15_path():
    return "/root/autodl-tmp/hf-cache/sd15-local"


def flux_path():
    dirs = glob.glob("/root/autodl-tmp/hf-cache/models--black-forest-labs--"
                     "FLUX.1-dev/snapshots/*/")
    if not dirs:
        raise FileNotFoundError("FLUX snapshot not found under hf-cache")
    return dirs[0]
