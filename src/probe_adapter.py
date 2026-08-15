"""Alpha-conditioned residual adapter for the single-attribute (lighting) probe.

Injects a lightweight, scalar-alpha-conditioned additive residual into a few
frozen SDXL U-Net blocks via forward hooks. Lighting is largely a global tonal
effect, so a per-channel additive bias (FiLM-like) at several depths is a
sensible, low-parameter inductive bias. Gates init at 0 => starts as identity.
"""
from typing import List, Tuple
import torch
import torch.nn as nn


# ---- which frozen U-Net modules to inject into ----
def select_injection_modules(unet, include_conv_out: bool = False) -> List[Tuple[str, nn.Module]]:
    """Resnet outputs across mid + up blocks. conv_out is OFF by default: directly
    modulating the predicted eps destabilizes multi-step sampling (collapses to noise)."""
    mods = []
    if getattr(unet, "mid_block", None) is not None and hasattr(unet.mid_block, "resnets"):
        mods.append(("mid.resnet", unet.mid_block.resnets[-1]))
    for i, up in enumerate(unet.up_blocks):
        if hasattr(up, "resnets") and len(up.resnets):
            mods.append((f"up{i}.resnet0", up.resnets[0]))
    if include_conv_out:
        mods.append(("conv_out", unet.conv_out))
    return mods


@torch.no_grad()
def probe_channel_dims(unet, modules, device, dtype) -> List[int]:
    """One dry-run forward to record each hooked module's output channel count."""
    dims = {}
    handles = []
    for idx, (_, m) in enumerate(modules):
        def hook(mod, inp, out, i=idx):
            t = out[0] if isinstance(out, tuple) else out
            dims[i] = t.shape[1]
        handles.append(m.register_forward_hook(hook))
    lat = torch.randn(1, unet.config.in_channels, 96, 96, device=device, dtype=dtype)
    t = torch.tensor([500], device=device)
    ehs = torch.randn(1, 77, unet.config.cross_attention_dim, device=device, dtype=dtype)
    add_text = torch.randn(1, 1280, device=device, dtype=dtype)   # SDXL pooled text embed
    add_time = torch.zeros(1, 6, device=device, dtype=dtype)      # 6 micro-cond values
    unet(lat, t, encoder_hidden_states=ehs,
         added_cond_kwargs={"text_embeds": add_text, "time_ids": add_time})
    for h in handles:
        h.remove()
    return [dims[i] for i in range(len(modules))]


class AlphaResidualAdapter(nn.Module):
    """FiLM modulation conditioned on scalar alpha: out = out*(1+g*scale) + g*shift.
    Multiplicative scale survives downstream GroupNorm better than a pure bias."""
    def __init__(self, channels: List[int], hidden: int = 128, mode: str = "film"):
        super().__init__()
        self.mode = mode
        self.channels = list(channels)
        m = 2 if mode == "film" else 1
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, c * m))
            for c in channels
        ])
        # per-block scalar gate, init 0 -> tanh(0)=0 -> identity at start
        self.gates = nn.Parameter(torch.zeros(len(channels)))

    def modulation(self, idx: int, alpha: torch.Tensor):
        """alpha: (B,1) -> (scale, shift) each (B,C), gated & bounded (tanh keeps the
        multiplicative scale in a safe range so multi-step sampling stays stable)."""
        c = self.channels[idx]
        g = torch.tanh(self.gates[idx])
        o = self.mlps[idx](alpha)
        if self.mode == "film":
            scale = 0.3 * torch.tanh(o[:, :c])   # bounded ~[-0.3, 0.3]
            return g * scale, g * o[:, c:]
        return None, g * o

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class AdapterHookManager:
    """Registers forward hooks that add the adapter residual to each module output.
    Set the current alpha (B,1) before each U-Net forward."""
    def __init__(self, adapter: AlphaResidualAdapter, modules):
        self.adapter = adapter
        self.modules = modules
        self.alpha = None      # (B,1) tensor
        self.handles = []

    def set_alpha(self, alpha: torch.Tensor):
        self.alpha = alpha

    def _make_hook(self, idx):
        def hook(mod, inp, out):
            if self.alpha is None:
                return out
            is_tuple = isinstance(out, tuple)
            t = out[0] if is_tuple else out
            scale, shift = self.adapter.modulation(idx, self.alpha.to(t.dtype))
            def bcast(x):  # (B,C) -> match feature batch (CFG doubling) then (B,C,1,1)
                if x.shape[0] != t.shape[0] and t.shape[0] % x.shape[0] == 0:
                    x = x.repeat(t.shape[0] // x.shape[0], 1)
                return x[:, :, None, None]
            if scale is not None:
                t = t * (1 + bcast(scale))
            t = t + bcast(shift)
            return (t,) + out[1:] if is_tuple else t
        return hook

    def __enter__(self):
        for idx, (_, m) in enumerate(self.modules):
            self.handles.append(m.register_forward_hook(self._make_hook(idx)))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []
