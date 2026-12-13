"""Vision-tower adapters used by model configs."""

from __future__ import annotations

from typing import Optional

import timm
import torch
from torch import nn
from transformers import ViTModel


UNI2H_MODEL_ID = "hf-hub:MahmoodLab/UNI2-h"


def load_uni2h_model(*, pretrained: bool = True, cache_dir: Optional[str] = None):
    """Create a UNI2-h timm model."""

    timm_kwargs = {
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    if cache_dir is not None:
        timm_kwargs["cache_dir"] = cache_dir
    return timm.create_model(UNI2H_MODEL_ID, pretrained=pretrained, **timm_kwargs)


class HfVisionModel(nn.Module):
    """Adapter for Hugging Face and timm vision encoders."""

    def __init__(
        self,
        hf_model_name_or_path: str,
        virchow2_special_configs: bool = False,
        uni2h_special_configs: bool = False,
    ) -> None:
        super().__init__()
        self.is_virchow2 = bool(virchow2_special_configs)
        self.is_uni2h = bool(uni2h_special_configs)

        if self.is_virchow2:
            self.trunk = timm.create_model(
                "hf-hub:paige-ai/Virchow2",
                pretrained=True,
                mlp_layer=timm.layers.SwiGLUPacked,
                act_layer=torch.nn.SiLU,
            )
        elif self.is_uni2h:
            self.trunk = load_uni2h_model()
        else:
            self.trunk = ViTModel.from_pretrained(hf_model_name_or_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.trunk(x)
        if self.is_virchow2:
            return output[:, 0]
        if self.is_uni2h:
            return output
        return output.pooler_output

    def lock(self, unlocked_groups: int = 0, freeze_bn_stats: bool = False):
        del unlocked_groups, freeze_bn_stats
        self.trunk.requires_grad_(False)

    def set_grad_checkpointing(self, enable: bool = True):
        if hasattr(self.trunk, "set_grad_checkpointing"):
            self.trunk.set_grad_checkpointing(enable)
        elif hasattr(self.trunk, "gradient_checkpointing_enable") and enable:
            self.trunk.gradient_checkpointing_enable()
