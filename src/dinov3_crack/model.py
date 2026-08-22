import os
import sys
import json
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_FEATURE_DIMS = {
    "dinov3_vits16": 384,
    "dinov3_vits16plus": 384,
    "dinov3_vitb16": 768,
    "dinov3_vitl16": 1024,
    "dinov3_vitl16plus": 1024,
    "dinov3_vith16plus": 1280,
    "dinov3_vit7b16": 4096,
}


def _expand_path(value):
    if value is None:
        return None
    text = os.path.expandvars(os.path.expanduser(str(value))).strip()
    if "$" in text:
        return None
    return text or None


def _pad_to_multiple(x, multiple):
    if int(multiple) <= 1:
        return x, x.shape[-2:]

    height, width = x.shape[-2:]
    pad_h = (int(multiple) - height % int(multiple)) % int(multiple)
    pad_w = (int(multiple) - width % int(multiple)) % int(multiple)
    if pad_h == 0 and pad_w == 0:
        return x, (height, width)
    return F.pad(x, (0, pad_w, 0, pad_h), mode="reflect"), (height, width)


def _as_tuple(value):
    if isinstance(value, str):
        return tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if isinstance(value, int):
        return (value,)
    return tuple(int(item) for item in value)


def _resolve_official_weights(backbones_module, weights):
    if weights is None:
        return None
    if isinstance(weights, str):
        text = weights.strip()
        lowered = text.lower()
        if lowered in {"default", "lvd1689m"}:
            return backbones_module.Weights.LVD1689M
        if lowered == "sat493m":
            return backbones_module.Weights.SAT493M
    return weights


_SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


def _read_safetensors(path):
    path = Path(path).expanduser()
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
        data = handle.read()

    tensors = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dtype_name = str(info["dtype"]).upper()
        if dtype_name not in _SAFETENSORS_DTYPES:
            raise ValueError(f"Unsupported safetensors dtype for {key}: {dtype_name}")
        start, end = (int(value) for value in info["data_offsets"])
        shape = tuple(int(value) for value in info["shape"])
        raw = bytearray(data[start:end])
        tensor = torch.frombuffer(raw, dtype=_SAFETENSORS_DTYPES[dtype_name]).clone()
        tensors[key] = tensor.reshape(shape)
    return tensors


def _convert_hf_dinov3_vit_state_dict(state_dict):
    if not any(key.startswith("embeddings.") for key in state_dict):
        return state_dict

    converted = {}
    direct_map = {
        "embeddings.cls_token": "cls_token",
        "embeddings.mask_token": "mask_token",
        "embeddings.register_tokens": "storage_tokens",
        "embeddings.patch_embeddings.weight": "patch_embed.proj.weight",
        "embeddings.patch_embeddings.bias": "patch_embed.proj.bias",
        "norm.weight": "norm.weight",
        "norm.bias": "norm.bias",
    }
    for source_key, target_key in direct_map.items():
        if source_key in state_dict:
            value = state_dict[source_key]
            if source_key == "embeddings.mask_token" and value.ndim == 3 and value.shape[1] == 1:
                value = value.squeeze(1)
            converted[target_key] = value

    layer_ids = sorted(
        {
            int(parts[1])
            for key in state_dict
            if key.startswith("layer.")
            for parts in [key.split(".")]
            if len(parts) > 2 and parts[1].isdigit()
        }
    )
    for layer_id in layer_ids:
        prefix = f"layer.{layer_id}"
        target = f"blocks.{layer_id}"
        for name in ("weight", "bias"):
            q_key = f"{prefix}.attention.q_proj.{name}"
            k_key = f"{prefix}.attention.k_proj.{name}"
            v_key = f"{prefix}.attention.v_proj.{name}"
            if q_key in state_dict and k_key in state_dict and v_key in state_dict:
                converted[f"{target}.attn.qkv.{name}"] = torch.cat(
                    [state_dict[q_key], state_dict[k_key], state_dict[v_key]], dim=0
                )
            elif name == "bias" and q_key in state_dict and v_key in state_dict:
                converted[f"{target}.attn.qkv.bias"] = torch.cat(
                    [state_dict[q_key], torch.zeros_like(state_dict[q_key]), state_dict[v_key]], dim=0
                )

        block_map = {
            f"{prefix}.attention.o_proj.weight": f"{target}.attn.proj.weight",
            f"{prefix}.attention.o_proj.bias": f"{target}.attn.proj.bias",
            f"{prefix}.layer_scale1.lambda1": f"{target}.ls1.gamma",
            f"{prefix}.layer_scale2.lambda1": f"{target}.ls2.gamma",
            f"{prefix}.mlp.up_proj.weight": f"{target}.mlp.fc1.weight",
            f"{prefix}.mlp.up_proj.bias": f"{target}.mlp.fc1.bias",
            f"{prefix}.mlp.down_proj.weight": f"{target}.mlp.fc2.weight",
            f"{prefix}.mlp.down_proj.bias": f"{target}.mlp.fc2.bias",
            f"{prefix}.norm1.weight": f"{target}.norm1.weight",
            f"{prefix}.norm1.bias": f"{target}.norm1.bias",
            f"{prefix}.norm2.weight": f"{target}.norm2.weight",
            f"{prefix}.norm2.bias": f"{target}.norm2.bias",
        }
        for source_key, target_key in block_map.items():
            if source_key in state_dict:
                converted[target_key] = state_dict[source_key]
    return converted


def _missing_key_allowed(key):
    return key == "rope_embed.periods" or key.endswith(".attn.qkv.bias_mask")


class DINOv3BackboneLoader:
    def __init__(self, cfg):
        self.cfg = dict(cfg)

    def load(self):
        backend = str(self.cfg.get("dinov3_backend", "torch_hub")).strip().lower()
        if backend == "torch_hub":
            return self._load_torch_hub()
        if backend == "hf":
            return self._load_huggingface()
        if backend == "mock":
            return MockDINOv3Backbone(
                embed_dim=int(self.cfg.get("dinov3_feature_dim", 768)),
                patch_size=int(self.cfg.get("dinov3_patch_size", 16)),
            )
        raise ValueError(f"Unsupported DINOv3 backend: {backend}")

    def _load_torch_hub(self):
        repo = _expand_path(self.cfg.get("dinov3_repo", "external/dinov3"))
        model_name = str(self.cfg.get("dinov3_model_name", "dinov3_vitb16")).strip()
        source = str(self.cfg.get("dinov3_source", "local")).strip()
        weights = _expand_path(self.cfg.get("dinov3_weights", ""))

        if bool(self.cfg.get("dinov3_direct_backbone", True)) and repo is not None:
            repo_path = Path(repo)
            if repo_path.exists():
                return self._load_official_backbone_direct(repo_path, model_name, weights)

        kwargs = {"source": source}
        if weights is not None:
            kwargs["weights"] = weights

        return torch.hub.load(repo, model_name, **kwargs)

    def _load_official_backbone_direct(self, repo_path, model_name, weights):
        repo_path = Path(repo_path).expanduser().resolve()
        repo_text = str(repo_path)
        if repo_text not in sys.path:
            sys.path.insert(0, repo_text)

        from dinov3.hub import backbones

        if not hasattr(backbones, model_name):
            raise ValueError(f"Official DINOv3 backbones.py has no model named {model_name}")

        factory = getattr(backbones, model_name)
        weights = _resolve_official_weights(backbones, weights)
        if bool(self.cfg.get("dinov3_require_weights", False)) and weights is None:
            raise ValueError(
                "DINOv3 pretrained weights are required. Set DINOV3_WEIGHTS or "
                "dinov3_weights to LVD1689M, SAT493M, a local checkpoint path, or an official URL."
            )
        pretrained = bool(self.cfg.get("dinov3_pretrained", weights is not None))
        if not pretrained:
            return factory(pretrained=False)
        if isinstance(weights, str) and weights.endswith(".safetensors") and Path(weights).expanduser().exists():
            model = factory(pretrained=False)
            state_dict = _convert_hf_dinov3_vit_state_dict(_read_safetensors(weights))
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            missing = [key for key in missing if not _missing_key_allowed(key)]
            if missing or unexpected:
                raise RuntimeError(
                    "Failed to load DINOv3 safetensors cleanly: "
                    f"missing={missing[:20]}, unexpected={unexpected[:20]}"
                )
            return model
        if weights is None:
            return factory(pretrained=True)
        return factory(pretrained=True, weights=weights)

    def _load_huggingface(self):
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError("transformers is required for dinov3_backend=hf") from exc

        model_name = str(
            self.cfg.get("dinov3_hf_model", "facebook/dinov3-vitb16-pretrain-lvd1689m")
        ).strip()
        return AutoModel.from_pretrained(model_name)


class MockDINOv3Backbone(nn.Module):
    def __init__(self, embed_dim=768, patch_size=16):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.patch_size = int(patch_size)
        self.stem = nn.Conv2d(3, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=3, padding=1, groups=1),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )

    def get_intermediate_layers(self, x, n=(0, 1, 2, 3), reshape=True, return_class_token=False):
        del reshape
        feats = []
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
            feats.append(x)
        selected = [feats[index] for index in n]
        if return_class_token:
            cls = [feat.mean(dim=(2, 3)) for feat in selected]
            return list(zip(selected, cls))
        return selected


class DINOv3FeatureExtractor(nn.Module):
    def __init__(self, backbone, feature_layers=(2, 5, 8, 11), patch_size=16, freeze=True):
        super().__init__()
        self.backbone = backbone
        self.feature_layers = _as_tuple(feature_layers)
        self.patch_size = int(patch_size)
        self.freeze = bool(freeze)
        self.set_trainable(not self.freeze)

    def set_trainable(self, trainable):
        for param in self.backbone.parameters():
            param.requires_grad = bool(trainable)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x):
        x, original_size = _pad_to_multiple(x, self.patch_size)
        if self.freeze:
            with torch.no_grad():
                features = self._forward_features(x)
        else:
            features = self._forward_features(x)
        return features, original_size

    def _forward_features(self, x):
        if hasattr(self.backbone, "get_intermediate_layers"):
            try:
                outputs = self.backbone.get_intermediate_layers(
                    x,
                    n=self.feature_layers,
                    reshape=True,
                    return_class_token=False,
                )
            except TypeError:
                outputs = self.backbone.get_intermediate_layers(x, n=self.feature_layers)
            return self._normalize_outputs(outputs, x.shape[-2:])

        try:
            outputs = self.backbone(pixel_values=x, output_hidden_states=True)
        except TypeError:
            outputs = self.backbone(x)
        if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
            selected = [outputs.hidden_states[index] for index in self.feature_layers]
            return self._normalize_outputs(selected, x.shape[-2:])
        return self._normalize_outputs(outputs, x.shape[-2:])

    def _normalize_outputs(self, outputs, input_size):
        if isinstance(outputs, dict):
            for key in ("features", "hidden_states", "x_norm_patchtokens", "last_hidden_state"):
                if key in outputs:
                    outputs = outputs[key]
                    break

        if torch.is_tensor(outputs):
            outputs = [outputs]

        features = []
        for item in list(outputs):
            if isinstance(item, (tuple, list)):
                item = item[0]
            features.append(self._to_spatial_map(item, input_size))
        return features

    def _to_spatial_map(self, tensor, input_size):
        if tensor.ndim == 4:
            return tensor

        if tensor.ndim != 3:
            raise ValueError(f"Unsupported DINOv3 feature shape: {tuple(tensor.shape)}")

        batch, tokens, channels = tensor.shape
        grid_h = max(1, int(input_size[0]) // self.patch_size)
        grid_w = max(1, int(input_size[1]) // self.patch_size)
        grid_tokens = grid_h * grid_w

        if tokens == grid_tokens + 1:
            tensor = tensor[:, 1:, :]
        elif tokens != grid_tokens:
            side = int(round(tokens ** 0.5))
            if side * side != tokens:
                raise ValueError(
                    f"Cannot reshape {tokens} tokens into a feature map for input {input_size}"
                )
            grid_h = side
            grid_w = side

        return tensor.transpose(1, 2).reshape(batch, channels, grid_h, grid_w).contiguous()


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )


class DINOv3LinearSegmentationHead(nn.Module):
    """Official-style linear head: resize features, concatenate, dropout, 1x1 conv."""

    def __init__(self, feature_dim, feature_count, out_channels=1, dropout=0.1, use_batchnorm=True):
        super().__init__()
        in_channels = int(feature_dim) * int(feature_count)
        self.dropout = nn.Dropout2d(float(dropout))
        self.norm = nn.BatchNorm2d(in_channels) if bool(use_batchnorm) else nn.Identity()
        self.proj = nn.Conv2d(in_channels, int(out_channels), kernel_size=1)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.proj.bias, 0.0)

    def forward(self, features, output_size):
        target_size = features[0].shape[-2:]
        resized = [
            F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            for feature in features
        ]
        x = torch.cat(resized, dim=1)
        x = self.proj(self.norm(self.dropout(x)))
        return F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)


class DINOv3FPNCrackHead(nn.Module):
    def __init__(
        self,
        feature_dim,
        feature_count,
        decoder_channels=256,
        out_channels=1,
        dropout=0.1,
    ):
        super().__init__()
        feature_dim = int(feature_dim)
        decoder_channels = int(decoder_channels)
        self.lateral = nn.ModuleList(
            [nn.Conv2d(feature_dim, decoder_channels, kernel_size=1) for _ in range(int(feature_count))]
        )
        self.refine = nn.Sequential(
            ConvBNAct(decoder_channels * int(feature_count), decoder_channels),
            nn.Dropout2d(float(dropout)),
            ConvBNAct(decoder_channels, decoder_channels // 2),
            nn.Conv2d(decoder_channels // 2, int(out_channels), kernel_size=1),
        )

    def forward(self, features, output_size):
        target_size = features[0].shape[-2:]
        fused = []
        for feature, lateral in zip(features, self.lateral):
            projected = lateral(feature)
            projected = F.interpolate(projected, size=target_size, mode="bilinear", align_corners=False)
            fused.append(projected)
        x = torch.cat(fused, dim=1)
        x = self.refine(x)
        return F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)


class ImageLevelGate(nn.Module):
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(int(feature_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, features):
        pooled = torch.stack([feature.mean(dim=(2, 3)) for feature in features], dim=0).mean(dim=0)
        return self.classifier(pooled).squeeze(1)


class DINOv3CrackSegmentationModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        model_name = str(self.cfg.get("dinov3_model_name", "dinov3_vitb16")).strip()
        feature_dim = int(self.cfg.get("dinov3_feature_dim", MODEL_FEATURE_DIMS.get(model_name, 768)))
        feature_layers = _as_tuple(self.cfg.get("dinov3_feature_layers", (2, 5, 8, 11)))
        freeze_backbone = bool(self.cfg.get("dinov3_freeze_backbone", True))
        patch_size = int(self.cfg.get("dinov3_patch_size", 16))

        backbone = DINOv3BackboneLoader(self.cfg).load()
        self.encoder = DINOv3FeatureExtractor(
            backbone=backbone,
            feature_layers=feature_layers,
            patch_size=patch_size,
            freeze=freeze_backbone,
        )

        decoder_type = str(self.cfg.get("dinov3_decoder", "fpn")).strip().lower()
        if decoder_type == "linear":
            self.decoder = DINOv3LinearSegmentationHead(
                feature_dim=feature_dim,
                feature_count=len(feature_layers),
                out_channels=1,
                dropout=float(self.cfg.get("dinov3_dropout", 0.1)),
                use_batchnorm=bool(self.cfg.get("dinov3_head_batchnorm", True)),
            )
        elif decoder_type == "fpn":
            self.decoder = DINOv3FPNCrackHead(
                feature_dim=feature_dim,
                feature_count=len(feature_layers),
                decoder_channels=int(self.cfg.get("dinov3_decoder_channels", 256)),
                out_channels=1,
                dropout=float(self.cfg.get("dinov3_dropout", 0.1)),
            )
        else:
            raise ValueError(f"Unsupported dinov3_decoder: {decoder_type}")

        self.use_image_gate = bool(self.cfg.get("dinov3_image_gate", True))
        self.image_gate = (
            ImageLevelGate(feature_dim=feature_dim, hidden_dim=int(self.cfg.get("dinov3_gate_hidden_dim", 256)))
            if self.use_image_gate
            else None
        )
        self.apply_gate_to_mask = bool(self.cfg.get("dinov3_apply_gate_to_mask", False))

    def encoder_parameters(self):
        yield from self.encoder.parameters()

    def decoder_parameters(self):
        yield from self.decoder.parameters()
        if self.image_gate is not None:
            yield from self.image_gate.parameters()

    def apply_encoder_freeze_mode(self):
        if self.encoder.freeze:
            self.encoder.backbone.eval()

    def forward(self, x):
        input_size = x.shape[-2:]
        features, _ = self.encoder(x)
        logits = self.decoder(features, output_size=input_size)

        if self.image_gate is None:
            return logits

        image_logits = self.image_gate(features)
        if self.apply_gate_to_mask:
            gate_log_prob = F.logsigmoid(image_logits).view(-1, 1, 1, 1)
            logits = logits + gate_log_prob

        return {
            "logits": logits,
            "image_logits": image_logits,
        }


def build_dinov3_crack_model(cfg):
    return DINOv3CrackSegmentationModel(cfg)
