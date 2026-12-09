"""Vision Mamba (Vim) for the native classification loop.

Matches the hustvl/Vim "midclstok" checkpoints: a class token in the middle of the patch sequence and
bidirectional ("v2") Mamba mixers whose forward and backward scans have separate parameters.
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_VIM_SIZES = {
    "vim_tiny": {"embed_dim": 192, "depth": 24},
    "vim_small": {"embed_dim": 384, "depth": 24},
    "vim_base": {"embed_dim": 768, "depth": 24},
}


class _RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class _BiMamba(nn.Module):
    def __init__(self, d_model, scan, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.scan = scan
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        for suffix in ("", "_b"):
            setattr(
                self,
                "conv1d" + suffix,
                nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1),
            )
            setattr(self, "x_proj" + suffix, nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False))
            dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            nn.init.uniform_(dt_proj.weight, -(self.dt_rank**-0.5), self.dt_rank**-0.5)
            dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(
                min=1e-4
            )
            with torch.no_grad():
                dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            setattr(self, "dt_proj" + suffix, dt_proj)
            a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
            setattr(self, "A" + suffix + "_log", nn.Parameter(torch.log(a)))
            setattr(self, "D" + suffix, nn.Parameter(torch.ones(self.d_inner)))

    def _scan(self, x, z, suffix):
        length = x.shape[-1]
        conv = getattr(self, "conv1d" + suffix)
        x = F.silu(conv(x)[..., :length])
        x_dbl = getattr(self, "x_proj" + suffix)(x.transpose(1, 2))
        dt, b, c = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt_proj = getattr(self, "dt_proj" + suffix)
        dt = (dt @ dt_proj.weight.t()).transpose(1, 2)
        a = -torch.exp(getattr(self, "A" + suffix + "_log").float())
        return self.scan(
            x.contiguous(),
            dt.contiguous(),
            a,
            b.transpose(1, 2).contiguous(),
            c.transpose(1, 2).contiguous(),
            getattr(self, "D" + suffix).float(),
            z=z.contiguous(),
            delta_bias=dt_proj.bias.float(),
            delta_softplus=True,
        )

    def forward(self, hidden):
        xz = self.in_proj(hidden).transpose(1, 2)
        x, z = xz.chunk(2, dim=1)
        forward = self._scan(x, z, "")
        backward = self._scan(x.flip([-1]), z.flip([-1]), "_b").flip([-1])
        return self.out_proj(((forward + backward) / 2).transpose(1, 2).to(hidden.dtype))


class _VimBlock(nn.Module):
    def __init__(self, dim, scan):
        super().__init__()
        self.mixer = _BiMamba(dim, scan)
        self.norm = _RMSNorm(dim)

    def forward(self, hidden, residual):
        residual = hidden.float() if residual is None else residual + hidden.float()
        return self.mixer(self.norm(residual.to(self.norm.weight.dtype))), residual


class VisionMamba(nn.Module):
    def __init__(self, embed_dim, depth, scan, num_classes=1000, image_size=224, patch_size=16):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, embed_dim, patch_size, patch_size)
        num_patches = (image_size // patch_size) ** 2
        self.token_position = num_patches // 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList([_VimBlock(embed_dim, scan) for _ in range(depth)])
        self.norm_f = _RMSNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, images):
        x = self.patch_embed.proj(images).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((x[:, : self.token_position], cls, x[:, self.token_position :]), dim=1) + self.pos_embed
        residual = None
        for layer in self.layers:
            x, residual = layer(x, residual)
        residual = residual + x.float()
        x = self.norm_f(residual.to(self.norm_f.weight.dtype))
        return self.head(x[:, self.token_position])


def _load_pretrained(model, checkpoint, num_classes):
    # Official Vim checkpoints are DeiT-style: the weights ride next to the training args as an
    # argparse.Namespace. weights_only still refuses every other pickled object.
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    if "head.weight" not in state:
        raise RuntimeError(f"Vim checkpoint {checkpoint} has no head.weight")
    if num_classes != state["head.weight"].shape[0]:
        state = {k: v for k, v in state.items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("head.") or num_classes == 1000]
    if missing or unexpected:
        raise RuntimeError(f"Vim checkpoint mismatch: missing={missing} unexpected={unexpected}")


def build_vim(name, num_classes, image_size, checkpoint=""):
    if name not in _VIM_SIZES:
        raise ValueError(f"unknown Vision Mamba model {name!r}; known {sorted(_VIM_SIZES)}")
    # The CUDA scan is the only supported kernel: mamba_ssm's pure-PyTorch reference scan would run
    # silently and make the throughput meaningless. A missing extension fails here.
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    model = VisionMamba(num_classes=num_classes, image_size=image_size, scan=selective_scan_fn, **_VIM_SIZES[name])
    if checkpoint:
        _load_pretrained(model, checkpoint, num_classes)
    return model


def resolve_hf_file(model_id, filename):
    """Absolute path of ``filename`` in a cached HF repo, without network."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_id, filename, local_files_only=True)  # nosec B615 # offline snapshot staged by cvs (HF_HUB_OFFLINE), no hub download
