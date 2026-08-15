"""Multi-branch LoRA sliders: N independent low-rank branches on each attention
projection, each with its own scalar scale. Used for jointly-trained, mutually-
exclusive attribute sliders (brightness / saturation)."""
from typing import List
import torch
import torch.nn as nn


class MultiLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, n: int = 2, rank: int = 4, lora_alpha: float = 4.0):
        super().__init__()
        self.base = base
        self.n = n
        self.downs = nn.ModuleList([nn.Linear(base.in_features, rank, bias=False) for _ in range(n)])
        self.ups = nn.ModuleList([nn.Linear(rank, base.out_features, bias=False) for _ in range(n)])
        for d in self.downs:
            nn.init.kaiming_uniform_(d.weight, a=5 ** 0.5)
        for u in self.ups:
            nn.init.zeros_(u.weight)                 # start = identity
        self.scaling = lora_alpha / rank
        self.scales = [0.0] * n                      # per-branch strength, set externally

    def forward(self, x):
        out = self.base(x)
        for i in range(self.n):
            if self.scales[i] != 0.0:
                lo = self.ups[i](self.downs[i](x.to(self.downs[i].weight.dtype))).to(out.dtype)
                out = out + self.scales[i] * self.scaling * lo
        return out


def inject_multi_lora(unet, n: int = 2, rank: int = 4, lora_alpha: float = 4.0,
                      targets=("attn1", "attn2")) -> List[MultiLoRALinear]:
    mods = []
    for name, mod in list(dict(unet.named_modules()).items()):
        if not (name.startswith("mid_block") or name.startswith("up_blocks")):
            continue
        if not any(name.endswith(t) for t in targets):
            continue
        for proj in ("to_q", "to_k", "to_v"):
            if hasattr(mod, proj):
                lin = getattr(mod, proj)
                w = MultiLoRALinear(lin, n, rank, lora_alpha).to(lin.weight.device, lin.weight.dtype)
                setattr(mod, proj, w); mods.append(w)
        if hasattr(mod, "to_out") and isinstance(mod.to_out, (nn.ModuleList, nn.Sequential)):
            lin = mod.to_out[0]
            w = MultiLoRALinear(lin, n, rank, lora_alpha).to(lin.weight.device, lin.weight.dtype)
            mod.to_out[0] = w; mods.append(w)
    return mods


class MultiSliderScale:
    def __init__(self, mods: List[MultiLoRALinear]):
        self.mods = mods
        self.n = mods[0].n if mods else 0

    def set(self, idx: int, val: float):
        for m in self.mods:
            m.scales[idx] = float(val)

    def zero(self):
        for m in self.mods:
            m.scales = [0.0] * m.n

    def trainable_parameters(self):
        ps = []
        for m in self.mods:
            for i in range(m.n):
                ps += list(m.downs[i].parameters()) + list(m.ups[i].parameters())
        return ps

    def state_dict(self):
        sd = {}
        for j, m in enumerate(self.mods):
            for i in range(m.n):
                sd[f"{j}.{i}.down"] = m.downs[i].weight
                sd[f"{j}.{i}.up"] = m.ups[i].weight
        return sd

    def load_state_dict(self, sd):
        for j, m in enumerate(self.mods):
            for i in range(m.n):
                m.downs[i].weight.data.copy_(sd[f"{j}.{i}.down"])
                m.ups[i].weight.data.copy_(sd[f"{j}.{i}.up"])
