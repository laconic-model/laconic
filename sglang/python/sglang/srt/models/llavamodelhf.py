from transformers import AutoTokenizer
from sglang.srt.managers.mm_utils import general_mm_embed_routine
from sglang.srt.multimodal.mm_utils import (
    get_anyres_image_grid_shape,
    unpad_image,
    unpad_image_shape,
)
from sglang.srt.utils.common import flatten_nested_list
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
import math
import torch
import torch.nn as nn
from mmengine.config import Config, ConfigDict
from mmengine import print_log
import logging
from typing import Optional, List, Union
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, PretrainedConfig, PreTrainedModel, GenerationMixin, Qwen3Config
from transformers.integrations import is_deepspeed_zero3_enabled
from xtuner.pallava.flip.fflip import VisionModel
from xtuner.registry import BUILDER
from xtuner.model.modules import dispatch_modules
from xtuner.pallava.projector import (QFormerProjectorConfig, QFormerProjectorModel)
from xtuner.model.modules.dispatch import SUPPORT_FLASH1, SUPPORT_FLASH2
from xtuner.model.utils import (LoadWoInit, find_all_linear_names,
                    guess_load_checkpoint,
                    make_inputs_require_grad,
                    prepare_inputs_labels_for_multimodal, traverse_dict,
                    )
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
import numpy as np


# qwen3 official checkpoint to sglang merged checkpoint format translator
import re

_MLP_GATE_RE = re.compile(
    r"^llm\.model\.layers\.(\d+)\.mlp\.gate_proj\.weight$"
)
_MLP_UP_RE = re.compile(
    r"^llm\.model\.layers\.(\d+)\.mlp\.up_proj\.weight$"
)

_Q_RE = re.compile(
    r"^llm\.model\.layers\.(\d+)\.self_attn\.q_proj\.weight$"
)
_K_RE = re.compile(
    r"^llm\.model\.layers\.(\d+)\.self_attn\.k_proj\.weight$"
)
_V_RE = re.compile(
    r"^llm\.model\.layers\.(\d+)\.self_attn\.v_proj\.weight$"
)


def fuse_qwen2_mlp_layer(sd, layer_idx):
    base = f"llm.model.layers.{layer_idx}.mlp."

    gate_key  = base + "gate_proj.weight"
    up_key    = base + "up_proj.weight"
    down_key  = base + "down_proj.weight"
    fused_key = base + "gate_up_proj.weight"

    if fused_key in sd:
        return  # already fused

    if gate_key not in sd or up_key not in sd:
        raise KeyError(f"Missing gate/up proj in layer {layer_idx}")

    gate_w = sd[gate_key]
    up_w   = sd[up_key]

    # [2 * intermediate, hidden]
    fused_w = torch.cat([gate_w, up_w], dim=0)

    sd[fused_key] = fused_w

    del sd[gate_key]
    del sd[up_key]

    # down_proj
    if down_key not in sd:
        raise KeyError(f"Missing down_proj in layer {layer_idx}")


def fuse_all_qwen2_mlp_layers(state_dict):
    layer_ids = infer_qwen2_mlp_layers(state_dict)

    for layer_idx in layer_ids:
        fuse_qwen2_mlp_layer(state_dict, layer_idx)

    return state_dict


def pinpoints_to_resolutions(pinpoints: np.array, image_size: int):
    return (pinpoints * image_size).tolist()


class LLaVAConfigHF(PretrainedConfig):
    model_type = 'LLaVAModelHF'
    _auto_class = 'AutoModelForImageTextToText'
    _keys_to_ignore_on_load_missing = [r"position_ids"]
    
    def __init__(
        self,
        llm_config=None,
        visual_encoder_config=None,
        vision_config=None,
        freeze_llm=False,
        freeze_visual_encoder=False,
        visual_select_layer=-2,
        projector_depth=1,
        cross_attention_freq=1,
        num_hidden_layers=6,
        use_activation_checkpointing=True,
        max_position_embeddings=None,
        pretrained_pth=None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.llm_config = llm_config
        # Support both visual_encoder_config and vision_config for backward compatibility
        self.visual_encoder_config = visual_encoder_config
        self.vision_config = vision_config or visual_encoder_config
        self.freeze_llm = freeze_llm
        self.freeze_visual_encoder = freeze_visual_encoder
        self.visual_select_layer = visual_select_layer
        self.projector_depth = projector_depth
        self.cross_attention_freq = cross_attention_freq
        self.num_hidden_layers = num_hidden_layers
        self.use_activation_checkpointing = use_activation_checkpointing
        self.max_position_embeddings = max_position_embeddings
        self.pretrained_pth = pretrained_pth
        # process **kwargs
        if "text_config" in kwargs:
            # create a new PretrainedConfig object from kwargs["text_config"]
            self.text_config = PretrainedConfig.from_dict(kwargs.pop("text_config"))
        if "vision_config" in kwargs:
            # create a new PretrainedConfig object from kwargs["vision_config"]
            self.vision_config = PretrainedConfig.from_dict(kwargs.pop("vision_config"))
        if "projector_config" in kwargs:
            # create a new QFormerProjectorConfig object from kwargs["projector_config"]
            self.projector_config = QFormerProjectorConfig.from_dict(kwargs.pop("projector_config"))
        if "llm_lora" in kwargs:
            self.llm_lora = dict(kwargs.pop("llm_lora"))
        if "image_grid_pinpoints" in kwargs:
            self.image_grid_pinpoints = kwargs.pop("image_grid_pinpoints")


class LLaVAModelHF(PreTrainedModel, GenerationMixin):
    config_class = LLaVAConfigHF
    base_model_prefix = 'LLaVAModelHF'
    supports_gradient_checkpointing = True
    supports_quantization = True
    supports_cache = True
    
    def __init__(self, config, llm=None, visual_encoder=None, tokenizer=None, image_processor=None, llm_lora=None, visual_encoder_lora=None, pretrained_pth=None,
                 projector=None, **kwargs):
        super().__init__(config)
        self.freeze_llm = config.freeze_llm
        self.freeze_visual_encoder = config.freeze_visual_encoder
        self.visual_select_layer = config.visual_select_layer
        self.tokenizer = tokenizer

        self.image_processor = image_processor
        self.use_sglang_qwen2_layers = False
        
        with LoadWoInit():
            if llm is None:
                # For from_pretrained usage
                from transformers import AutoModelForCausalLM, CONFIG_MAPPING
                # build an empty model from config
                llm_config = config.llm_config
                # Convert dict to PretrainedConfig if needed
                if isinstance(llm_config, dict):
                    # infer the config type from llm_config["_name_or_path"]
                    llm_config_template = AutoConfig.from_pretrained(llm_config["_name_or_path"], trust_remote_code=True)
                    # update llm_config with llm_config_template
                    llm_config_template.update(llm_config)
                    llm_config = llm_config_template
                if isinstance(llm_config, Qwen3Config):
                    self.llm = Qwen3ForCausalLM(llm_config)
                    self.use_sglang_qwen2_layers = True
                else:
                    self.llm = AutoModelForCausalLM.from_config(llm_config, trust_remote_code=True)
            elif isinstance(llm, dict):
                llm = self._dispatch_lm_model_cfg(llm, config.max_position_embeddings)
                self.llm = self._build_from_cfg_or_module(llm)
            else:
                self.llm = llm
            
            # print(self.llm.config)
            # once loaded, update self.config.text_config with self.llm.config
            self.llm.config.use_cache = True
            self.config.text_config = self.llm.config
            
            if visual_encoder is None:
                # For from_pretrained usage
                if hasattr(config, 'visual_encoder_config') and config.visual_encoder_config is not None:
                    visual_encoder_config = config.visual_encoder_config
                    if isinstance(visual_encoder_config, dict):
                        if "open_clip_model_name" in visual_encoder_config:
                            self.visual_encoder = VisionModel.from_pretrained(
                                visual_encoder_config["open_clip_model_name"])
                        else:
                            # For dict config, use existing visual config if available
                            self.visual_encoder = VisionModel.from_pretrained(
                                visual_encoder_config.get("pretrained_model_name_or_path", "openai/clip-vit-base-patch16"))
                    else:
                        self.visual_encoder = VisionModel.from_pretrained(visual_encoder_config)
            elif isinstance(visual_encoder, dict):
                if "open_clip_model_name" in visual_encoder:
                    checkpoint = torch.load(visual_encoder["pretrained_model_name_or_path"], map_location="cpu")
                    print_log(
                        f"loading model: {visual_encoder['open_clip_model_name']}",
                        logger="current",
                        level=logging.INFO,
                    )
                    self.visual_encoder = VisionModel.from_pretrained(visual_encoder["open_clip_model_name"])
                    print_log(
                        f"loading checkpoint: {visual_encoder['pretrained_model_name_or_path']}",
                        logger="current",
                        level=logging.INFO,
                    )
                    missing_keys, unexpected_keys = self.visual_encoder.load_state_dict(checkpoint, strict=False)
                    if missing_keys:
                        print_log(f"Missing keys when loading visual_encoder: {missing_keys}", logger="current", level=logging.WARNING)
                    if unexpected_keys:
                        print_log(f"Unexpected keys when loading visual_encoder: {unexpected_keys}", logger="current", level=logging.WARNING)
                else:
                    self.visual_encoder = self._build_from_cfg_or_module(visual_encoder)
            else:
                self.visual_encoder = visual_encoder
                
            # once loaded, update self.config.visual_config with self.visual_encoder.config
            if hasattr(self.visual_encoder, 'config'):
                self.config.visual_config = self.visual_encoder.config
            
            self.image_size = self.visual_encoder.config.image_size
            self.patch_size = self.visual_encoder.config.patch_size
            self.image_feature_len = self.visual_encoder.config.hidden_size
            self.num_patches_per_side = self.image_size // self.patch_size
            self.image_grid_pinpoints = pinpoints_to_resolutions(
                np.array([(1,4), (2,2), (4,1), (1,5), (5,1), (1,6), (2,3), 
                          (3,2), (6,1), (1,7), (7,1), (1,8), (2,4), (4,2), (8,1)]), 
                          self.image_size
                )
            self.image_token_index = 151669

            dispatch_modules(self.llm)
            
            if projector is None:
                projector_config = QFormerProjectorConfig(
                    visual_hidden_size=self.visual_encoder.config.hidden_size,
                    llm_hidden_size=self.llm.config.hidden_size,
                    depth=config.projector_depth,
                    cross_attention_freq=config.cross_attention_freq,
                    num_hidden_layers=config.num_hidden_layers)
                self.config.projector_config = projector_config
                self.projector = QFormerProjectorModel(projector_config).to(
                    self.visual_encoder.dtype)
            else:
                self.projector = projector
                projector_config = QFormerProjectorConfig(
                    visual_hidden_size=self.visual_encoder.config.hidden_size,
                    llm_hidden_size=self.llm.config.hidden_size,
                    depth=config.projector_depth,
                    cross_attention_freq=config.cross_attention_freq,
                    num_hidden_layers=config.num_hidden_layers)
                self.config.projector_config = projector_config
            
            print('Projector Parameters:', sum(p.numel() for p in self.projector.parameters()))

        if self.freeze_llm:
            self.llm.requires_grad_(False)
        if self.freeze_visual_encoder:
            self.visual_encoder.requires_grad_(False)

        if config.use_activation_checkpointing:
            # For backward compatibility
            if hasattr(self.llm, 'enable_input_require_grads'):
                self.llm.enable_input_require_grads()
            else:
                self.llm.get_input_embeddings().register_forward_hook(
                    make_inputs_require_grad)
            if hasattr(self.visual_encoder, 'enable_input_require_grads'):
                self.visual_encoder.enable_input_require_grads()
            else:
                self.visual_encoder.get_input_embeddings(
                ).register_forward_hook(make_inputs_require_grad)
            self.projector.enable_input_require_grads()

            # enable gradient (activation) checkpointing for memory efficiency
            self.gradient_checkpointing_enable()

        if hasattr(self.config, 'llm_lora') and self.config.llm_lora is not None:
            llm_lora = self.config.llm_lora
        self.use_llm_lora = llm_lora is not None
        self.use_visual_encoder_lora = visual_encoder_lora is not None

        if self.use_llm_lora:
            self._prepare_llm_for_lora(llm_lora, config.use_activation_checkpointing)
        if self.use_visual_encoder_lora:
            self._prepare_visual_encoder_for_lora(
                visual_encoder_lora, config.use_activation_checkpointing)

        if self.config.pretrained_pth is not None:
            pretrained_pth = self.config.pretrained_pth
        
        if pretrained_pth is not None:
            pretrained_state_dict = guess_load_checkpoint(pretrained_pth)
            missing_keys, unexpected_keys = self.load_state_dict(pretrained_state_dict, strict=False)
            if missing_keys:
                print(f"Missing keys when loading model: {missing_keys}")
            if unexpected_keys:
                print(f"Unexpected keys when loading model: {unexpected_keys}")
            print(f'Load pretrained weight from {pretrained_pth}')

        self._is_init = True
        self.is_first_iter = True

        print('LLM trainable Parameters:', sum(p.numel() for p in self.llm.parameters() if p.requires_grad))


    def _parse_lora_config(self, lora_config):
        if isinstance(lora_config, dict) or isinstance(
                lora_config, Config) or isinstance(lora_config, ConfigDict):
            lora_config = BUILDER.build(lora_config)
        return lora_config

    def _prepare_llm_for_lora(self,
                              lora_config,
                              use_activation_checkpointing=True):
        lora_config = self._parse_lora_config(lora_config)
        self.llm = prepare_model_for_kbit_training(
            self.llm, use_activation_checkpointing)
        if lora_config.target_modules is None:
            modules = find_all_linear_names(self.llm)
            lora_config.target_modules = modules
        self.llm = get_peft_model(self.llm, lora_config)

    def _prepare_visual_encoder_for_lora(self,
                                         lora_config,
                                         use_activation_checkpointing=True):
        lora_config = self._parse_lora_config(lora_config)
        if lora_config.target_modules is None:
            modules = find_all_linear_names(self.visual_encoder)
            lora_config.target_modules = modules
        self.visual_encoder = get_peft_model(self.visual_encoder, lora_config)

    def init_weights(self):
        pass

    def load_weights(self, weights):
        """
        Iterator-based weight loader.
        Supports:
        - Qwen2 MLP gate/up -> gate_up_proj fusion
        - Qwen3 attention q/k/v -> qkv_proj fusion
        """

        llm_state_dict = self.llm.state_dict()
        visual_encoder_state_dict = self.visual_encoder.state_dict()
        projector_state_dict = self.projector.state_dict()

        use_sglang = bool(self.use_sglang_qwen2_layers)
        if use_sglang:
            logging.info("Enabling weight conversion from official qwen to sglang. Will take a while...")

        pending_mlp = {}   # layer_idx -> {"gate": Tensor, "up": Tensor}
        pending_qkv = {}   # layer_idx -> {"q": Tensor, "k": Tensor, "v": Tensor}

        for k, v in weights:
            # ================= LLM =================
            if k.startswith("llm."):
                llm_key = k.replace("llm.", "", 1)

                if use_sglang:
                    # -------- MLP gate --------
                    m = _MLP_GATE_RE.match(k)
                    if m:
                        i = int(m.group(1))
                        entry = pending_mlp.setdefault(i, {})
                        entry["gate"] = v
                        if "up" in entry:
                            fused = torch.cat([entry["gate"], entry["up"]], dim=0)
                            llm_state_dict[
                                f"model.layers.{i}.mlp.gate_up_proj.weight"
                            ].copy_(fused)
                            del pending_mlp[i]
                        continue

                    # -------- MLP up --------
                    m = _MLP_UP_RE.match(k)
                    if m:
                        i = int(m.group(1))
                        entry = pending_mlp.setdefault(i, {})
                        entry["up"] = v
                        if "gate" in entry:
                            fused = torch.cat([entry["gate"], entry["up"]], dim=0)
                            llm_state_dict[
                                f"model.layers.{i}.mlp.gate_up_proj.weight"
                            ].copy_(fused)
                            del pending_mlp[i]
                        continue

                    # -------- Q --------
                    m = _Q_RE.match(k)
                    if m:
                        i = int(m.group(1))
                        entry = pending_qkv.setdefault(i, {})
                        entry["q"] = v
                        if len(entry) == 3:
                            fused = torch.cat(
                                [entry["q"], entry["k"], entry["v"]], dim=0
                            )
                            llm_state_dict[
                                f"model.layers.{i}.self_attn.qkv_proj.weight"
                            ].copy_(fused)
                            del pending_qkv[i]
                        continue

                    # -------- K --------
                    m = _K_RE.match(k)
                    if m:
                        i = int(m.group(1))
                        entry = pending_qkv.setdefault(i, {})
                        entry["k"] = v
                        if len(entry) == 3:
                            fused = torch.cat(
                                [entry["q"], entry["k"], entry["v"]], dim=0
                            )
                            llm_state_dict[
                                f"model.layers.{i}.self_attn.qkv_proj.weight"
                            ].copy_(fused)
                            del pending_qkv[i]
                        continue

                    # -------- V --------
                    m = _V_RE.match(k)
                    if m:
                        i = int(m.group(1))
                        entry = pending_qkv.setdefault(i, {})
                        entry["v"] = v
                        if len(entry) == 3:
                            fused = torch.cat(
                                [entry["q"], entry["k"], entry["v"]], dim=0
                            )
                            llm_state_dict[
                                f"model.layers.{i}.self_attn.qkv_proj.weight"
                            ].copy_(fused)
                            del pending_qkv[i]
                        continue

                llm_state_dict[llm_key].copy_(v)

            # ================= Visual Encoder =================
            elif k.startswith("visual_encoder."):
                visual_encoder_state_dict[
                    k.replace("visual_encoder.", "", 1)
                ].copy_(v)

            # ================= Projector =================
            elif k.startswith("projector."):
                projector_state_dict[
                    k.replace("projector.", "", 1)
                ].copy_(v)

        # Validate the assembled inputs.
        if use_sglang:
            if pending_mlp:
                raise RuntimeError(
                    f"Unmatched MLP gate/up weights at layers: {sorted(pending_mlp)}"
                )
            if pending_qkv:
                raise RuntimeError(
                    f"Unmatched QKV weights at layers: {sorted(pending_qkv)}"
                )

    def save_pretrained(self, save_directory, *args, **kwargs):
        """
        Save the model and its configuration to a directory.
        """
        # Save config first
        self.config.save_pretrained(save_directory)
        
        # Save model weights
        super().save_pretrained(save_directory, *args, **kwargs)
        
        # Save tokenizer if available
        if self.tokenizer is not None:
            # Ensure special tokens are added before saving
            from xtuner.utils import DEFAULT_IMAGE_TOKEN
            from transformers import AddedToken
            
            # Add image token if not already present
            if DEFAULT_IMAGE_TOKEN not in self.tokenizer.get_vocab():
                self.tokenizer.add_tokens(
                    AddedToken(DEFAULT_IMAGE_TOKEN, special=True, normalized=False),
                    special_tokens=True,
                )
            
            # Add pad token if not already present
            if self.tokenizer.pad_token is None:
                self.tokenizer.add_special_tokens({"pad_token": "<pad>"})
            
            # Save tokenizer
            self.tokenizer.save_pretrained(save_directory)
        
        # Save image processor if available
        if self.image_processor is not None:
            self.image_processor.save_pretrained(save_directory)
    
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """
        Override from_pretrained to handle LLaVA-specific loading.
        """
        # Load tokenizer and image processor if they're in the directory
        from transformers import AutoTokenizer, AutoImageProcessor, AutoConfig
        import os
        
        # Check if tokenizer files exist
        tokenizer = None
        if os.path.exists(os.path.join(pretrained_model_name_or_path, 'tokenizer_config.json')):
            try:
                tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
            except Exception as e:
                print(f"Warning: Failed to load tokenizer: {e}")
        
        # Check if image processor files exist
        image_processor = None
        if os.path.exists(os.path.join(pretrained_model_name_or_path, 'preprocessor_config.json')):
            try:
                image_processor = AutoImageProcessor.from_pretrained(pretrained_model_name_or_path, use_fast=True)
            except Exception as e:
                print(f"Warning: Failed to load image processor: {e}")
        
        # Use config from kwargs if provided, otherwise load from pretrained
        config = kwargs.pop('config', None)
        if config is None:
            config = AutoConfig.from_pretrained(pretrained_model_name_or_path, trust_remote_code=True)
        
        # Create model instance
        model = cls(
            config=config,
            tokenizer=tokenizer,
            image_processor=image_processor,
            # Pass other necessary parameters from kwargs if needed
            llm_lora=kwargs.get('llm_lora'),
            visual_encoder_lora=kwargs.get('visual_encoder_lora')
        )
        
        # Load model weights using transformers' built-in functionality
        # This automatically handles multiple safetensors files with index.json
        from transformers.modeling_utils import load_sharded_checkpoint
        load_sharded_checkpoint(
            model,
            pretrained_model_name_or_path,
            strict=False,
        )
        
        return model
    
    @staticmethod
    def _prepare_for_long_context_training(cfg, llm_cfg,
                                           max_position_embeddings):

        orig_rope_scaling = getattr(llm_cfg, 'rope_scaling', None)
        if orig_rope_scaling is None:
            orig_rope_scaling = {'factor': 1}

        orig_rope_scaling_factor = orig_rope_scaling[
            'factor'] if 'factor' in orig_rope_scaling.keys() else 1
        orig_ctx_len = getattr(llm_cfg, 'max_position_embeddings', None)
        if orig_ctx_len:
            orig_ctx_len *= orig_rope_scaling_factor
            if max_position_embeddings > orig_ctx_len:
                scaling_factor = float(
                    math.ceil(max_position_embeddings / orig_ctx_len))
                llm_cfg.rope_scaling = {
                    'type': 'linear',
                    'factor': scaling_factor
                }

        # hardcode for internlm2
        llm_cfg.attn_implementation = 'flash_attention_2'
        cfg.config = llm_cfg

        return cfg, llm_cfg

    @staticmethod
    def _prepare_for_flash_attn(cfg, llm_cfg):
        cls_name = type(llm_cfg).__name__
        SUPPORT_SDPA_ATTN = ('LlamaConfig', 'GemmaConfig', 'MistralConfig',
                             'MixtralConfig', 'Qwen2Config', 'Qwen2MoeConfig',
                             'Starcoder2Config', 'Starcoder2Config',
                             'Phi3Config')
        SUPPORT_FLASH_ATTN2 = ('InternLM2Config', 'LlamaConfig', 'GemmaConfig',
                               'MistralConfig', 'MixtralConfig', 'Qwen2Config',
                               'Qwen2MoeConfig', 'Starcoder2Config',
                               'Starcoder2Config', 'Phi3Config')

        torch_dtype = torch.bfloat16 if (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()) \
            else torch.float16

        if getattr(cfg, 'attn_implementation', None) is not None:
            # Flash Attention 2.0 only supports torch.float16 and
            # torch.bfloat16 dtypes
            if cfg.attn_implementation == 'flash_attention_2':
                cfg.torch_dtype = torch_dtype
        elif SUPPORT_FLASH2 and cls_name in SUPPORT_FLASH_ATTN2:
            cfg.torch_dtype = torch_dtype
            cfg.attn_implementation = 'flash_attention_2'
        elif SUPPORT_FLASH1 and cls_name in SUPPORT_SDPA_ATTN:
            cfg.attn_implementation = 'sdpa'

        return cfg, llm_cfg

    @staticmethod
    def _prepare_for_qlora_zero3(cfg):
        if (not is_deepspeed_zero3_enabled()) or (not hasattr(
                cfg, 'quantization_config')):
            return cfg

        torch_dtype = torch.bfloat16 if (
            torch.cuda.is_available() and torch.cuda.is_bf16_supported()) \
            else torch.float16

        cfg.torch_dtype = torch_dtype
        quantization_config = cfg.quantization_config
        quantization_config.bnb_4bit_compute_dtype = torch_dtype
        quantization_config.bnb_4bit_quant_storage = torch_dtype

        return cfg

    def _dispatch_lm_model_cfg(self, cfg, max_position_embeddings=None):
        cfg = self._prepare_for_qlora_zero3(cfg)
        pretrained_model_name_or_path = cfg.pretrained_model_name_or_path
        llm_cfg = AutoConfig.from_pretrained(
            pretrained_model_name_or_path, trust_remote_code=True)
        cfg, llm_cfg = self._prepare_for_flash_attn(cfg, llm_cfg)
        if max_position_embeddings is not None:
            cfg, llm_cfg = self._prepare_for_long_context_training(
                cfg, llm_cfg, max_position_embeddings)
        return cfg

    def _build_from_cfg_or_module(self, cfg_or_mod):
        if isinstance(cfg_or_mod, nn.Module):
            return cfg_or_mod
        elif isinstance(cfg_or_mod, dict):
            traverse_dict(cfg_or_mod)
            return BUILDER.build(cfg_or_mod)
        else:
            raise NotImplementedError
        
    def pad_input_ids(self, input_ids: List[int], image_inputs: MultimodalInputs):
        image_sizes = flatten_nested_list(
            [item.image_sizes for item in image_inputs.mm_items]
        )
        # print("[DEBUG] image_sizes:", image_sizes)
        # print("[DEBUG] len(input_ids):", len(input_ids))
        # print("[DEBUG] input_ids:", input_ids)
        # print("[DEBUG] decoded input_ids:", self.tokenizer.decode(input_ids))

        pad_values = [item.pad_value for item in image_inputs.mm_items]
        # pad_values = [151669]

        # # hardcode for spatial_unpad + anyres
        # if any(
        #     item.modality == Modality.MULTI_IMAGES or item.modality == Modality.VIDEO
        #     for item in image_inputs.mm_items
        # ):
        #     image_aspect_ratio = "pad"
        # else:
        image_aspect_ratio = "anyres"
        offset_list = []
        image_inputs.image_pad_len = []
        for image_idx, image_s in enumerate(image_sizes):
            if len(image_sizes) > 16:
                # 2x2 pooling with stride 2
                new_image_feature_len = (
                    math.ceil(self.image_size / self.patch_size / 2) ** 2
                )
            else:
                new_image_feature_len = self.image_feature_len  # multi-image

            height = width = self.num_patches_per_side
            if "anyres" in image_aspect_ratio:
                num_patch_width, num_patch_height = get_anyres_image_grid_shape(
                    image_s,
                    self.image_grid_pinpoints,
                    self.image_size,
                )
                h = num_patch_height * height
                w = num_patch_width * width
                # new_h, new_w = unpad_image_shape(h, w, image_s)
                # print("[DEBUG] new_h, new_w:", new_h, new_w) # 14, 14

                # if "anyres_max" in self.config.image_aspect_ratio:
                #     matched_anyres_max_num_patches = re.match(
                #         r"anyres_max_(\d+)", self.config.image_aspect_ratio
                #     )
                #     if matched_anyres_max_num_patches:
                #         max_num_patches = int(matched_anyres_max_num_patches.group(1))
                #     # times = math.sqrt(h * w / (max_num_patches * unit**2))
                #     times = math.sqrt(
                #         new_h * new_w / (max_num_patches * self.image_feature_len)
                #     )
                #     if times > 1.1:
                #         new_h = int(new_h // times)
                #         new_w = int(new_w // times)
                # new_image_feature_len += new_h * (new_w + 1)
                new_image_feature_len = height * width

            try:
                offset = input_ids.index(self.image_token_index)
            except ValueError:
                offset = 0
            # old_len + pad_len - 1, because we need to remove image_token_id
            input_ids = (
                input_ids[:offset]
                + [pad_values[image_idx % len(pad_values)]] * new_image_feature_len
                + input_ids[offset + 1 :]
            )
            offset_list.append(offset)
            image_inputs.image_pad_len.append(new_image_feature_len)
            # print("[DEBUG] offset:", offset)
            # print("[DEBUG] padded input_ids:", input_ids)
            # print("[DEBUG] decoded padded input_ids:", self.tokenizer.decode(input_ids))

        image_inputs.image_offsets = offset_list
        logging.info(f"len(input_ids): {len(input_ids)}")
        return input_ids
    
    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        """Extract features from image inputs.

        Args:
            items: List of MultimodalDataItem objects containing image data
                Note that an item can be either "image" or "multi-images"

        Returns:
            torch.Tensor: features from image inputs, concatenated
        """
        features = []
        for item in items:
            # in each item, we assume pixel_values is always batched
            pixel_values = item.feature
            bs = len(pixel_values)
            max_patch_num = max(len(item) for item in pixel_values)
            pad_patch_count = []
            for i, item in enumerate(pixel_values):
                pad_patch_count.append(max_patch_num - len(item))
                current_patch_num = len(item)
                if current_patch_num < max_patch_num:
                    # nearest pad
                    pad_times = max_patch_num - current_patch_num
                    pad_tensor = pixel_values[i][-1].unsqueeze(0).repeat(pad_times, 1, 1, 1)
                    padded_tensor = torch.cat([pixel_values[i], pad_tensor], dim=0)
                    pixel_values[i] = padded_tensor

            image_outputs = self.visual_encoder(
                pixel_values, output_hidden_states=True
            )
            selected_image_feature = image_outputs.hidden_states[
                self.visual_select_layer
            ][:, 1:]
            seq_length, embed_dim = selected_image_feature.shape[1:]

            visual_embeds = selected_image_feature.view(bs, max_patch_num, seq_length, embed_dim)
            ori_pixel_embeds = visual_embeds[:, 0, :, :]
            patch_pixel_embeds = visual_embeds[:, 1:, :, :].reshape(bs, -1, embed_dim)

            patch_embeds_attns = torch.zeros(patch_pixel_embeds.size()[:-1], dtype=torch.long).to(ori_pixel_embeds.device)
            for i, count in enumerate(pad_patch_count):
                actual_seq_length = (max_patch_num - count) * seq_length
                patch_embeds_attns[i, :actual_seq_length] = 1
            processed_pixel_values = self.projector(ori_pixel_embeds, patch_pixel_embeds, patch_embeds_attns)

            features.append(
                processed_pixel_values
            )
        ret = torch.cat(features, dim=0)
        return ret
    
    def encode_images(self, pixel_values: List[torch.Tensor]) -> torch.Tensor:
        """Encode images into features.

        Args:
            pixel_values: List of torch.Tensor, each tensor is of shape (bs, 3, 224, 224)

        Returns:
            torch.Tensor: features from image inputs, concatenated
        """
        bs = len(pixel_values)
        # if pixel_values is a list and item in it is not tensor, convert it to tensor
        if isinstance(pixel_values, list) and not isinstance(pixel_values[0], torch.Tensor):
            pixel_values = [
                torch.tensor(item, device=self.visual_encoder.device, dtype=self.visual_encoder.dtype) 
                for item in pixel_values]
        max_patch_num = max(len(item) for item in pixel_values)
        pad_patch_count = []
        # print("[DEBUG] max_patch_num:", max_patch_num)
        # print("[DEBUG] pixel_values.shapes:", [item.shape for item in pixel_values])
        for i, item in enumerate(pixel_values):
            pad_patch_count.append(max_patch_num - len(item))
            current_patch_num = len(item)
            if current_patch_num < max_patch_num:
                # nearest pad
                pad_times = max_patch_num - current_patch_num
                pad_tensor = pixel_values[i][-1].unsqueeze(0).repeat(pad_times, 1, 1, 1)
                padded_tensor = torch.cat([pixel_values[i], pad_tensor], dim=0)
                pixel_values[i] = padded_tensor
        
        # if bs == 1, we need to add one dimension to pixel_values
        if bs == 1:
            pixel_values = pixel_values[0]
        else:
            pixel_values = torch.cat(pixel_values, dim=0)

        image_outputs = self.visual_encoder(
            pixel_values, output_hidden_states=True
        )
        # print("[DEBUG] image_outputs.hidden_states.shape:", image_outputs.hidden_states[self.visual_select_layer].shape)
        selected_image_feature = image_outputs.hidden_states[
            self.visual_select_layer
        ][:, 1:]
        # print("[DEBUG] selected_image_feature.shape:", selected_image_feature.shape)
        seq_length, embed_dim = selected_image_feature.shape[1:]

        visual_embeds = selected_image_feature.view(bs, max_patch_num, seq_length, embed_dim)
        ori_pixel_embeds = visual_embeds[:, 0, :, :]
        # print("[DEBUG] ori_pixel_embeds.shape:", ori_pixel_embeds.shape)
        patch_pixel_embeds = visual_embeds[:, 1:, :, :].reshape(bs, -1, embed_dim)
        # print("[DEBUG] patch_pixel_embeds.shape:", patch_pixel_embeds.shape)

        patch_embeds_attns = torch.zeros(patch_pixel_embeds.size()[:-1], dtype=torch.long).to(ori_pixel_embeds.device)
        for i, count in enumerate(pad_patch_count):
            actual_seq_length = (max_patch_num - count) * seq_length
            patch_embeds_attns[i, :actual_seq_length] = 1
        processed_pixel_values = self.projector(ori_pixel_embeds, patch_pixel_embeds, patch_embeds_attns)
        return processed_pixel_values

    # def forward(self, input_ids=None, attention_mask=None, pixel_values=None, labels=None, **kwargs):
    #     """
    #     Forward pass of the LLaVA model.
        
    #     Args:
    #         input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
    #             Indices of input sequence tokens in the vocabulary.
    #         attention_mask (`torch.FloatTensor` of shape `(batch_size, sequence_length)`):
    #             Mask to avoid performing attention on padding token indices.
    #         pixel_values (`torch.FloatTensor` of shape `(batch_size, num_patches, 3, 224, 224)`):
    #             The input images.
    #         labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, optional):
    #             Labels for computing the masked language modeling loss.
    #         **kwargs:
    #             Additional keyword arguments passed to the language model.
        
    #     Returns:
    #         `transformers.modeling_outputs.CausalLMOutputWithCrossAttentions` or similar output object.
    #     """
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional = None,
    ):
        image_inputs = forward_batch.mm_inputs

        if forward_batch.forward_mode.is_extend():
            # Clamp input ids. This is because the input_ids for the image tokens are
            # filled with the hash values of the image for the prefix matching in the radix attention.
            # There values are useless because their embeddings will be replaced by vision embeddings anyway.
            input_ids.clamp_(min=0, max=self.config.vocab_size - 1)

            # print("[DEBUG] input_ids:", input_ids)
            # debug: decode the input_ids
            # print("[DEBUG] input_ids decoded:", self.tokenizer.decode(input_ids))
            # Embed text inputs
            input_embeds = self.llm.model.embed_tokens(input_ids)

            # Got List[List[str]] extend it to List[str]
            # The length of the List should be equal to batch size
            modalities_list = []
            max_image_offset = []
            for im in image_inputs:
                if im:
                    modalities_list.extend([item.modality for item in im.mm_items])
                if im and im.image_offsets:
                    max_image_offset.append(
                        np.max(np.array(im.image_offsets) + np.array(im.image_pad_len))
                    )
                else:
                    max_image_offset.append(-1)

            start_positions = positions[forward_batch.extend_start_loc].cpu().numpy()
            need_vision = start_positions <= np.array(max_image_offset)

            if need_vision.any():
                bs = forward_batch.batch_size
                pixel_values = flatten_nested_list(
                    [
                        [item.feature for item in image_inputs[i].mm_items]
                        for i in range(bs)
                        if need_vision[i]
                    ]
                )
                image_sizes = [
                    flatten_nested_list(
                        [item.image_sizes for item in image_inputs[i].mm_items]
                    )
                    for i in range(bs)
                    if need_vision[i]
                ]

                ########## Encode Image ########

                if pixel_values[0].ndim == 4:
                    # llava-hd: BS, num_patch, C=3, H=336, W=336, num_patch obtained from process_images
                    np.concatenate(pixel_values, axis=0)
                    # ndim=4
                    # don't concat images here, because the visual_encoder will pad them
                    # concat_images = torch.tensor(
                    #     np.concatenate(pixel_values, axis=0),
                    #     device=self.visual_encoder.device,
                    #     dtype=self.visual_encoder.dtype,
                    # )
                    image_features = self.encode_images(pixel_values)
                    # split_sizes = [image.shape[0] for image in pixel_values]
                    # image_features = torch.split(image_features, split_sizes, dim=0)
                    # hd image_features: BS, num_patch, 576, 4096
                else:
                    # normal pixel: BS, C=3, H=336, W=336
                    # add one dimension to pixel_values
                    pixel_values = torch.tensor(
                        np.array(pixel_values), device=self.visual_encoder.device
                    ).unsqueeze(0) # 1, BS, C=3, H=336, W=336
                    image_features = self.encode_images(pixel_values)[0]
                    # image_features: BS, 576, 4096

                # Fill in the placeholder for the image
                extend_start_loc_cpu = forward_batch.extend_start_loc.cpu().numpy()
                extend_seq_lens = forward_batch.extend_seq_lens.cpu().numpy()
                prefix_lens_cpu = forward_batch.extend_prefix_lens_cpu
                pt = 0
                for i in range(bs):
                    if not need_vision[i]:
                        continue

                    start_idx = extend_start_loc_cpu[i]
                    seq_len = extend_seq_lens[i]
                    prefix_len = prefix_lens_cpu[i]

                    # print("[DEBUG] start_idx:", start_idx, "seq_len:", seq_len, "prefix_len:", prefix_len)
                    # print("[DEBUG] image_features.shape:", image_features.shape)

                    # Multiple images
                    for image_idx, image_offset in enumerate(
                        image_inputs[i].image_offsets
                    ):
                        if (
                            image_offset + image_inputs[i].image_pad_len[image_idx]
                            <= prefix_len
                        ):
                            continue
                        if image_offset >= prefix_len + seq_len:
                            break

                        tmp_image_feature = image_features[image_idx]
                        pad_len = tmp_image_feature.shape[0]

                        input_offset = image_offset - prefix_len
                        left_idx = start_idx + input_offset
                        right_idx = left_idx + pad_len
                        # print("[DEBUG] left_idx:", left_idx, "right_idx:", right_idx, "pad_len:", pad_len, "input_offset:", input_offset, "tmp_image_feature.shape:", tmp_image_feature.shape)
                        assert right_idx > start_idx
                        if input_offset < 0:
                            left_idx = start_idx
                            tmp_image_feature = tmp_image_feature[-input_offset:]
                        if right_idx > start_idx + seq_len:
                            tmp_image_feature = tmp_image_feature[
                                : start_idx + seq_len - right_idx
                            ]
                            right_idx = start_idx + seq_len
                        try:
                            input_embeds[left_idx:right_idx] = tmp_image_feature
                        except RuntimeError as e:
                            print(f"RuntimeError in image encoding: {e}")
                            print(f"{input_embeds.shape=}, {tmp_image_feature.shape=}")
                            print(
                                f"{start_idx=}, {image_offset=}, {prefix_len=}, {pad_len=}"
                            )
                    pt += 1

            return self.llm(
                input_ids, positions, forward_batch, input_embeds=input_embeds, pp_proxy_tensors=pp_proxy_tensors
            )
        elif forward_batch.forward_mode.is_decode():
            return self.llm(input_ids, positions, forward_batch, pp_proxy_tensors=pp_proxy_tensors)
    
    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, pixel_values=None, **kwargs):
        """
        Prepare inputs for generation.
        """
        inputs = self.llm.prepare_inputs_for_generation(input_ids, attention_mask=attention_mask, **kwargs)
        
        # Add pixel_values if present
        if pixel_values is not None:
            inputs['pixel_values'] = pixel_values
        
        return inputs
    
    def get_input_embeddings(self):
        """
        Get the input embeddings layer of the model.
        """
        return self.llm.get_input_embeddings()
    
    def set_input_embeddings(self, value):
        """
        Set the input embeddings layer of the model.
        """
        self.llm.set_input_embeddings(value)
    
    def get_vision_embeddings(self):
        """
        Get the input embeddings layer of the vision encoder.
        """
        if hasattr(self.visual_encoder, 'get_input_embeddings'):
            return self.visual_encoder.get_input_embeddings()
        elif hasattr(self.visual_encoder, 'embeddings'):
            return self.visual_encoder.embeddings
        elif hasattr(self.visual_encoder, 'vision_model') and hasattr(self.visual_encoder.vision_model, 'embeddings'):
            return self.visual_encoder.vision_model.embeddings
        else:
            raise AttributeError("Visual encoder does not have input embeddings")
    
    def set_vision_embeddings(self, value):
        """
        Set the input embeddings layer of the vision encoder.
        """
        if hasattr(self.visual_encoder, 'set_input_embeddings'):
            self.visual_encoder.set_input_embeddings(value)
        elif hasattr(self.visual_encoder, 'embeddings'):
            self.visual_encoder.embeddings = value
        elif hasattr(self.visual_encoder, 'vision_model') and hasattr(self.visual_encoder.vision_model, 'embeddings'):
            self.visual_encoder.vision_model.embeddings = value
        else:
            raise AttributeError("Visual encoder does not have input embeddings that can be set")
    
    def resize_token_embeddings(self, new_num_tokens=None, pad_to_multiple_of=None):
        """
        Resize the token embeddings layer.
        
        Args:
            new_num_tokens (`int`, optional):
                The new number of tokens in the vocabulary.
            pad_to_multiple_of (`int`, optional):
                If set, pad the embedding matrix to a multiple of this value.
        
        Returns:
            `torch.nn.Embedding`:
                The resized embedding layer.
        """
        return self.llm.resize_token_embeddings(new_num_tokens, pad_to_multiple_of)
    
    def gradient_checkpointing_enable(self):
        self.llm.gradient_checkpointing_enable()
        self.visual_encoder.gradient_checkpointing_enable()
        self.projector.gradient_checkpointing_enable()
    
    def gradient_checkpointing_disable(self):
        self.llm.gradient_checkpointing_disable()
        self.visual_encoder.gradient_checkpointing_disable()
        self.projector.gradient_checkpointing_disable()
    
    def prepare_decoder_input_ids_from_labels(self, labels):
        """
        Prepare decoder input IDs from labels.
        
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Labels for computing the masked language modeling loss.
        
        Returns:
            `torch.LongTensor` of shape `(batch_size, sequence_length)`:
                Decoder input IDs.
        """
        return self.llm.prepare_decoder_input_ids_from_labels(labels)
    
    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.llm, name)

EntryClass = [
    
    LLaVAModelHF,
    LLaVAConfigHF,
]
