from torchvision.models import ResNet34_Weights

from src.parallel import unwrap_model
from src.models.resnet34_unet_baseline import ResNet34UNetBaseline
from src.models.variants.attention import (
    DecoderSelfAttentionUNet,
    SkipCrossAttentionUNet,
    SkipGateAuxUNet,
    SkipGateUNet,
    TransformerBottleneckUNet,
    TransformerPrototypeUNet,
    TransformerSelfAttentionUNet,
    TransformerSkipGateUNet,
)
from src.models.variants.auxiliary import AuxiliaryHeadUNet
from src.models.variants.backbone import (
    ResNeXt50SkipGateUNet,
    ResNeXt50UNet,
    ResNet50SkipGateAuxUNet,
    ResNet50SkipGateContextUNet,
    ResNet50SkipGateUNet,
    ResNet50UNet,
)
from src.models.variants.context import SkipGateContextAuxUNet, SkipGateContextUNet


MODEL_REGISTRY = {
    "resnet34_unet_baseline": ResNet34UNetBaseline,
    "tbn_d1": TransformerBottleneckUNet,
    "tbn_d1_hnproto": TransformerPrototypeUNet,
    "tbn_d1_selfattn_d4d3": TransformerSelfAttentionUNet,
    "tbn_d1_skipgate_d4d3": TransformerSkipGateUNet,
    "skipgate_d4d3": SkipGateUNet,
    "skipgate_d4d3d2": SkipGateUNet,
    "skipgate_aux_d4d3d2": SkipGateAuxUNet,
    "skipxattn_d4d3": SkipCrossAttentionUNet,
    "skipxattn_d4d3d2": SkipCrossAttentionUNet,
    "skipgate_context_d4d3d2": SkipGateContextUNet,
    "skipgate_context_aux_d4d3d2": SkipGateContextAuxUNet,
    "selfattn_d4d3": DecoderSelfAttentionUNet,
    "resnet34_unet_aux": AuxiliaryHeadUNet,
    "resnet50_unet": ResNet50UNet,
    "resnet50_skipgate_d4d3d2": ResNet50SkipGateUNet,
    "resnet50_skipgate_context_d4d3d2": ResNet50SkipGateContextUNet,
    "resnet50_skipgate_aux_d4d3d2": ResNet50SkipGateAuxUNet,
    "resnext50_unet": ResNeXt50UNet,
    "resnext50_skipgate_d4d3d2": ResNeXt50SkipGateUNet,
}

MODEL_ALIASES = {
    "canonical_resnet34_unet_pw12": "resnet34_unet_baseline",
    "resnet34_unet": "resnet34_unet_baseline",
    "resnet34_unet_pw12": "resnet34_unet_baseline",
    "baseline": "resnet34_unet_baseline",
    "resnet34_unet_tbn_d1": "tbn_d1",
    "resnet34_unet_tbn_d1_hnproto": "tbn_d1_hnproto",
    "resnet34_unet_tbn_d1_selfattn_d4d3": "tbn_d1_selfattn_d4d3",
    "resnet34_unet_tbn_d1_skipgate_d4d3": "tbn_d1_skipgate_d4d3",
    "resnet34_unet_skipgate_d4d3": "skipgate_d4d3",
    "resnet34_unet_skipgate_d4d3d2": "skipgate_d4d3d2",
    "resnet34_unet_skipgate_aux_d4d3d2": "skipgate_aux_d4d3d2",
    "resnet34_unet_skipxattn_d4d3": "skipxattn_d4d3",
    "resnet34_unet_skipxattn_d4d3d2": "skipxattn_d4d3d2",
    "skip_cross_attention_d4d3": "skipxattn_d4d3",
    "skip_cross_attention_d4d3d2": "skipxattn_d4d3d2",
    "resnet34_unet_skipgate_context_d4d3d2": "skipgate_context_d4d3d2",
    "resnet34_unet_skipgate_context_aux_d4d3d2": "skipgate_context_aux_d4d3d2",
    "resnet34_unet_selfattn_d4d3": "selfattn_d4d3",
    "decoder_selfattn_d4d3": "selfattn_d4d3",
    "resnet50": "resnet50_unet",
    "resnet50_skipgate": "resnet50_skipgate_d4d3d2",
    "resnet50_skipgate_context": "resnet50_skipgate_context_d4d3d2",
    "resnet50_skipgate_aux": "resnet50_skipgate_aux_d4d3d2",
    "resnext50": "resnext50_unet",
    "resnext50_skipgate": "resnext50_skipgate_d4d3d2",
}


def normalize_model_variant(name):
    key = str(name or "resnet34_unet_baseline").strip()
    return MODEL_ALIASES.get(key, key)


def infer_model_variant(options):
    variant = str(options.get("model_variant", "")).strip()
    if variant:
        return normalize_model_variant(variant)

    model_name = str(options.get("model_name", "")).strip()
    if model_name in MODEL_ALIASES:
        return normalize_model_variant(model_name)

    if bool(options.get("prototype_attention_enable", False)):
        return "tbn_d1_hnproto"
    if bool(options.get("transformer_bottleneck_enable", False)):
        return "tbn_d1"
    if bool(options.get("skip_attention_enable", False)):
        return "skipgate_d4d3"
    if bool(options.get("self_attention_enable", False)):
        return "selfattn_d4d3"
    if (
        bool(options.get("deep_supervision_enable", False))
        or bool(options.get("boundary_aux_enable", False))
        or bool(options.get("deep_supervision", False))
        or bool(options.get("boundary_aux", False))
    ):
        return "resnet34_unet_aux"
    return "resnet34_unet_baseline"


def variant_kwargs_from_config(cfg):
    variant = infer_model_variant(cfg)
    default_skip_cross_attention_levels = ["d4", "d3", "d2"] if variant == "skipxattn_d4d3d2" else ["d4", "d3"]
    d4d3d2_skip_gate_variants = {
        "skipgate_d4d3d2",
        "skipgate_aux_d4d3d2",
        "skipgate_context_d4d3d2",
        "skipgate_context_aux_d4d3d2",
        "resnet50_skipgate_d4d3d2",
        "resnet50_skipgate_context_d4d3d2",
        "resnet50_skipgate_aux_d4d3d2",
        "resnext50_skipgate_d4d3d2",
    }
    default_skip_gate_levels = ["d4", "d3", "d2"] if variant in d4d3d2_skip_gate_variants else ["d4", "d3"]
    kwargs = {
        "transformer_bottleneck_layers": int(cfg.get("transformer_bottleneck_layers", 1)),
        "transformer_bottleneck_heads": int(cfg.get("transformer_bottleneck_heads", 8)),
        "transformer_bottleneck_dropout": float(cfg.get("transformer_bottleneck_dropout", 0.1)),
        "prototype_bank_path": cfg.get("prototype_bank_path", ""),
        "prototype_attention_heads": int(cfg.get("prototype_attention_heads", cfg.get("transformer_bottleneck_heads", 8))),
        "prototype_attention_dropout": float(cfg.get("prototype_attention_dropout", cfg.get("transformer_bottleneck_dropout", 0.1))),
        "skip_attention_levels": cfg.get("skip_attention_levels", default_skip_gate_levels),
        "skip_attention_gamma_init": float(cfg.get("skip_attention_gamma_init", 0.0)),
        "skip_cross_attention_levels": cfg.get("skip_cross_attention_levels", default_skip_cross_attention_levels),
        "skip_cross_attention_heads": int(cfg.get("skip_cross_attention_heads", 4)),
        "skip_cross_attention_dropout": float(cfg.get("skip_cross_attention_dropout", 0.1)),
        "skip_cross_attention_query_sr_ratios": cfg.get("skip_cross_attention_query_sr_ratios", {"d4": 2, "d3": 4, "d2": 8}),
        "skip_cross_attention_kv_sr_ratios": cfg.get("skip_cross_attention_kv_sr_ratios", {"d4": 1, "d3": 2, "d2": 4}),
        "skip_cross_attention_gamma_init": float(cfg.get("skip_cross_attention_gamma_init", 0.0)),
        "self_attention_levels": cfg.get("self_attention_levels", ["d4", "d3"]),
        "self_attention_heads": int(cfg.get("self_attention_heads", 4)),
        "self_attention_dropout": float(cfg.get("self_attention_dropout", 0.1)),
        "self_attention_sr_ratios": cfg.get("self_attention_sr_ratios", {"d4": 2, "d3": 4}),
        "self_attention_gamma_init": float(cfg.get("self_attention_gamma_init", 0.0)),
        "context_rates": cfg.get("context_rates", [1, 2, 4, 8]),
        "context_branch_channels": cfg.get("context_branch_channels"),
        "context_dropout": float(cfg.get("context_dropout", 0.1)),
        "context_gamma_init": float(cfg.get("context_gamma_init", 0.0)),
        "deep_supervision": bool(cfg.get("deep_supervision_enable", False)),
        "boundary_aux": bool(cfg.get("boundary_aux_enable", False)),
    }
    kwargs["model_variant"] = variant
    return kwargs


def prune_variant_kwargs(variant, kwargs):
    if variant == "resnet34_unet_baseline":
        return {}
    if variant in {"resnet50_unet", "resnext50_unet"}:
        return {}
    if variant in {"resnet50_skipgate_d4d3d2", "resnext50_skipgate_d4d3d2"}:
        return {
            "skip_attention_levels": kwargs.get("skip_attention_levels", ["d4", "d3", "d2"]),
            "skip_attention_gamma_init": kwargs.get("skip_attention_gamma_init", 0.0),
        }
    if variant == "resnet50_skipgate_aux_d4d3d2":
        return {
            "skip_attention_levels": kwargs.get("skip_attention_levels", ["d4", "d3", "d2"]),
            "skip_attention_gamma_init": kwargs.get("skip_attention_gamma_init", 0.0),
            "deep_supervision": kwargs.get("deep_supervision", False),
            "boundary_aux": kwargs.get("boundary_aux", False),
        }
    if variant == "resnet50_skipgate_context_d4d3d2":
        return {
            "skip_attention_levels": kwargs.get("skip_attention_levels", ["d4", "d3", "d2"]),
            "skip_attention_gamma_init": kwargs.get("skip_attention_gamma_init", 0.0),
            "context_rates": kwargs.get("context_rates", [1, 2, 4, 8]),
            "context_branch_channels": kwargs.get("context_branch_channels"),
            "context_dropout": kwargs.get("context_dropout", 0.1),
            "context_gamma_init": kwargs.get("context_gamma_init", 0.0),
        }
    if variant == "tbn_d1":
        return {
            "transformer_bottleneck_layers": kwargs.get("transformer_bottleneck_layers", 1),
            "transformer_bottleneck_heads": kwargs.get("transformer_bottleneck_heads", 8),
            "transformer_bottleneck_dropout": kwargs.get("transformer_bottleneck_dropout", 0.1),
        }
    if variant == "tbn_d1_hnproto":
        return {
            "transformer_bottleneck_layers": kwargs.get("transformer_bottleneck_layers", 1),
            "transformer_bottleneck_heads": kwargs.get("transformer_bottleneck_heads", 8),
            "transformer_bottleneck_dropout": kwargs.get("transformer_bottleneck_dropout", 0.1),
            "prototype_bank_path": kwargs.get("prototype_bank_path", ""),
            "prototype_attention_heads": kwargs.get("prototype_attention_heads", 8),
            "prototype_attention_dropout": kwargs.get("prototype_attention_dropout", 0.1),
        }
    if variant == "tbn_d1_selfattn_d4d3":
        return {
            "transformer_bottleneck_layers": kwargs.get("transformer_bottleneck_layers", 1),
            "transformer_bottleneck_heads": kwargs.get("transformer_bottleneck_heads", 8),
            "transformer_bottleneck_dropout": kwargs.get("transformer_bottleneck_dropout", 0.1),
            "self_attention_levels": kwargs.get("self_attention_levels", ["d4", "d3"]),
            "self_attention_heads": kwargs.get("self_attention_heads", 4),
            "self_attention_dropout": kwargs.get("self_attention_dropout", 0.1),
            "self_attention_sr_ratios": kwargs.get("self_attention_sr_ratios", {"d4": 2, "d3": 4}),
            "self_attention_gamma_init": kwargs.get("self_attention_gamma_init", 0.0),
        }
    if variant == "tbn_d1_skipgate_d4d3":
        return {
            "transformer_bottleneck_layers": kwargs.get("transformer_bottleneck_layers", 1),
            "transformer_bottleneck_heads": kwargs.get("transformer_bottleneck_heads", 8),
            "transformer_bottleneck_dropout": kwargs.get("transformer_bottleneck_dropout", 0.1),
            "skip_attention_levels": kwargs.get("skip_attention_levels", ["d4", "d3"]),
            "skip_attention_gamma_init": kwargs.get("skip_attention_gamma_init", 0.0),
        }
    if variant in {"skipgate_d4d3", "skipgate_d4d3d2"}:
        default_levels = ["d4", "d3", "d2"] if variant == "skipgate_d4d3d2" else ["d4", "d3"]
        return {
            "skip_attention_levels": kwargs.get("skip_attention_levels", default_levels),
            "skip_attention_gamma_init": kwargs.get("skip_attention_gamma_init", 0.0),
        }
    if variant == "skipgate_aux_d4d3d2":
        return {
            "skip_attention_levels": kwargs.get("skip_attention_levels", ["d4", "d3", "d2"]),
            "skip_attention_gamma_init": kwargs.get("skip_attention_gamma_init", 0.0),
            "deep_supervision": kwargs.get("deep_supervision", False),
            "boundary_aux": kwargs.get("boundary_aux", False),
        }
    if variant in {"skipxattn_d4d3", "skipxattn_d4d3d2"}:
        default_levels = ["d4", "d3", "d2"] if variant == "skipxattn_d4d3d2" else ["d4", "d3"]
        return {
            "skip_cross_attention_levels": kwargs.get("skip_cross_attention_levels", default_levels),
            "skip_cross_attention_heads": kwargs.get("skip_cross_attention_heads", 4),
            "skip_cross_attention_dropout": kwargs.get("skip_cross_attention_dropout", 0.1),
            "skip_cross_attention_query_sr_ratios": kwargs.get("skip_cross_attention_query_sr_ratios", {"d4": 2, "d3": 4, "d2": 8}),
            "skip_cross_attention_kv_sr_ratios": kwargs.get("skip_cross_attention_kv_sr_ratios", {"d4": 1, "d3": 2, "d2": 4}),
            "skip_cross_attention_gamma_init": kwargs.get("skip_cross_attention_gamma_init", 0.0),
        }
    if variant == "selfattn_d4d3":
        return {
            "self_attention_levels": kwargs.get("self_attention_levels", ["d4", "d3"]),
            "self_attention_heads": kwargs.get("self_attention_heads", 4),
            "self_attention_dropout": kwargs.get("self_attention_dropout", 0.1),
            "self_attention_sr_ratios": kwargs.get("self_attention_sr_ratios", {"d4": 2, "d3": 4}),
            "self_attention_gamma_init": kwargs.get("self_attention_gamma_init", 0.0),
        }
    if variant in {"skipgate_context_d4d3d2", "skipgate_context_aux_d4d3d2"}:
        pruned = {
            "skip_attention_levels": kwargs.get("skip_attention_levels", ["d4", "d3", "d2"]),
            "skip_attention_gamma_init": kwargs.get("skip_attention_gamma_init", 0.0),
            "context_rates": kwargs.get("context_rates", [1, 2, 4, 8]),
            "context_branch_channels": kwargs.get("context_branch_channels"),
            "context_dropout": kwargs.get("context_dropout", 0.1),
            "context_gamma_init": kwargs.get("context_gamma_init", 0.0),
        }
        if variant == "skipgate_context_aux_d4d3d2":
            pruned.update(
                {
                    "deep_supervision": kwargs.get("deep_supervision", False),
                    "boundary_aux": kwargs.get("boundary_aux", False),
                }
            )
        return pruned
    if variant == "resnet34_unet_aux":
        return {
            "deep_supervision": kwargs.get("deep_supervision", False),
            "boundary_aux": kwargs.get("boundary_aux", False),
        }
    return dict(kwargs)


def build_model(
    pretrained=True,
    allow_pretrained_fallback=True,
    model_variant=None,
    **variant_kwargs,
):
    options = dict(variant_kwargs)
    if model_variant is not None:
        options["model_variant"] = model_variant

    variant = infer_model_variant(options)
    if variant not in MODEL_REGISTRY:
        choices = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model_variant `{variant}`. Available variants: {choices}")

    model_cls = MODEL_REGISTRY[variant]
    model_kwargs = prune_variant_kwargs(variant, options)

    if not pretrained:
        model = model_cls(encoder_weights=None, **model_kwargs)
        model.model_variant = variant
        return model

    try:
        pretrained_weights = getattr(model_cls, "pretrained_weights", ResNet34_Weights.DEFAULT)
        model = model_cls(encoder_weights=pretrained_weights, **model_kwargs)
        model.model_variant = variant
        return model
    except Exception as exc:
        if not allow_pretrained_fallback:
            raise RuntimeError(
                "Pretrained encoder weights failed to load and "
                "allow_pretrained_fallback is disabled."
            ) from exc

        print("Warning: pretrained encoder weights failed; falling back to random initialization.")
        print(f"Detail: {exc}")
        model = model_cls(encoder_weights=None, **model_kwargs)
        model.model_variant = variant
        return model


def build_model_from_config(cfg):
    kwargs = variant_kwargs_from_config(cfg)
    return build_model(
        pretrained=bool(cfg.get("pretrained", False)),
        allow_pretrained_fallback=bool(cfg.get("allow_pretrained_fallback", True)),
        **kwargs,
    )


def collect_model_diagnostics(model):
    model = unwrap_model(model)
    diagnostics = {
        "model_variant": str(getattr(model, "model_variant", model.__class__.__name__)),
    }
    transformer = getattr(model, "transformer_bottleneck", None)
    if transformer is not None and hasattr(transformer, "gamma"):
        diagnostics["transformer_bottleneck_gamma"] = float(transformer.gamma.detach().cpu().item())

    prototype_attention = getattr(model, "prototype_attention", None)
    if prototype_attention is not None and hasattr(prototype_attention, "gamma"):
        diagnostics["prototype_attention_gamma"] = float(prototype_attention.gamma.detach().cpu().item())

    skip_gate_d4 = getattr(model, "skip_gate_d4", None)
    if skip_gate_d4 is not None and hasattr(skip_gate_d4, "gamma"):
        diagnostics["skip_gate_d4_gamma"] = float(skip_gate_d4.gamma.detach().cpu().item())

    skip_gate_d3 = getattr(model, "skip_gate_d3", None)
    if skip_gate_d3 is not None and hasattr(skip_gate_d3, "gamma"):
        diagnostics["skip_gate_d3_gamma"] = float(skip_gate_d3.gamma.detach().cpu().item())

    skip_gate_d2 = getattr(model, "skip_gate_d2", None)
    if skip_gate_d2 is not None and hasattr(skip_gate_d2, "gamma"):
        diagnostics["skip_gate_d2_gamma"] = float(skip_gate_d2.gamma.detach().cpu().item())

    context = getattr(model, "context", None)
    if context is not None and hasattr(context, "gamma"):
        diagnostics["context_gamma"] = float(context.gamma.detach().cpu().item())

    skip_xattn_d4 = getattr(model, "skip_xattn_d4", None)
    if skip_xattn_d4 is not None and hasattr(skip_xattn_d4, "gamma"):
        diagnostics["skip_xattn_d4_gamma"] = float(skip_xattn_d4.gamma.detach().cpu().item())

    skip_xattn_d3 = getattr(model, "skip_xattn_d3", None)
    if skip_xattn_d3 is not None and hasattr(skip_xattn_d3, "gamma"):
        diagnostics["skip_xattn_d3_gamma"] = float(skip_xattn_d3.gamma.detach().cpu().item())

    skip_xattn_d2 = getattr(model, "skip_xattn_d2", None)
    if skip_xattn_d2 is not None and hasattr(skip_xattn_d2, "gamma"):
        diagnostics["skip_xattn_d2_gamma"] = float(skip_xattn_d2.gamma.detach().cpu().item())

    self_attention_d4 = getattr(model, "self_attention_d4", None)
    if self_attention_d4 is not None and hasattr(self_attention_d4, "gamma"):
        diagnostics["self_attention_d4_gamma"] = float(self_attention_d4.gamma.detach().cpu().item())

    self_attention_d3 = getattr(model, "self_attention_d3", None)
    if self_attention_d3 is not None and hasattr(self_attention_d3, "gamma"):
        diagnostics["self_attention_d3_gamma"] = float(self_attention_d3.gamma.detach().cpu().item())

    return diagnostics
