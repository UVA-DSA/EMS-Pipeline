"""CLIP ViT-B/32 image encoder (inference-only), for the cardiac_v2 activity model.

Architecture and parameter names follow OpenAI CLIP's `VisionTransformer`
(https://github.com/openai/CLIP, MIT License) so its `model.visual` state_dict loads directly.
Output = `model.encode_image(x)`: an unnormalised 512-d embedding (do not L2-normalise).

Input: [B, 3, 224, 224] float32, RGB, preprocessed with
servers/container_inference/clip_preprocess.py::clip_preprocess_bgr.
"""
from collections import OrderedDict

import torch
import torch.nn as nn

# Frame preprocessing lives with the server: servers/container_inference/clip_preprocess.py
# (clip_preprocess_bgr), so the deployed code path is the one that gets verified.


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
        ]))
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [L, B, D]
        y = self.ln_1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int) -> None:
        super().__init__()
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resblocks(x)


class CLIPVisualEncoder(nn.Module):
    """OpenAI CLIP VisionTransformer; ViT-B/32 defaults."""

    def __init__(self, input_resolution: int = 224, patch_size: int = 32, width: int = 768,
                 layers: int = 12, heads: int = 12, output_dim: int = 512) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)                                     # [B, width, grid, grid]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = self.class_embedding.to(x.dtype).unsqueeze(0).unsqueeze(0).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).permute(1, 0, 2)                  # [L, B, D]
        x = self.transformer(x).permute(1, 0, 2)
        return self.ln_post(x[:, 0, :]) @ self.proj         # [B, 512]


def build_clip_visual(state_dict_path, device="cpu") -> CLIPVisualEncoder:
    """Build the encoder from a `model.visual` state_dict (bundle: clip_vitb32_visual_state_dict.pt)."""
    sd = torch.load(str(state_dict_path), map_location="cpu")
    width = sd["conv1.weight"].shape[0]
    patch = sd["conv1.weight"].shape[-1]
    grid = int(round((sd["positional_embedding"].shape[0] - 1) ** 0.5))
    layers = len({k.split(".")[2] for k in sd if k.startswith("transformer.resblocks.")})
    model = CLIPVisualEncoder(input_resolution=grid * patch, patch_size=patch, width=width, layers=layers,
                              heads=width // 64, output_dim=sd["proj"].shape[1])
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    return model.to(device).eval()
