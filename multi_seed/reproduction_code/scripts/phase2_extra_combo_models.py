import torch.nn.functional as F

from src.models.registry import MODEL_ALIASES, MODEL_REGISTRY
from src.models.resnet34_unet_baseline import ResNet34UNetBaseline
from src.transformer_blocks import (
    SkipAttentionGate,
    SpatialReductionSelfAttention,
    TransformerBottleneck,
)


def _self_attention_sr_ratios(value):
    return value or {"d4": 2, "d3": 4}


class SkipGateD4D3D2UNet(ResNet34UNetBaseline):
    model_variant = "skipgate_d4d3d2"

    def __init__(
        self,
        encoder_weights=None,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
        **_unused,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.skip_attention_levels = set(skip_attention_levels or ["d4", "d3", "d2"])
        self.skip_gate_d4 = (
            SkipAttentionGate(skip_channels=256, gate_channels=512, gamma_init=skip_attention_gamma_init)
            if "d4" in self.skip_attention_levels
            else None
        )
        self.skip_gate_d3 = (
            SkipAttentionGate(skip_channels=128, gate_channels=256, gamma_init=skip_attention_gamma_init)
            if "d3" in self.skip_attention_levels
            else None
        )
        self.skip_gate_d2 = (
            SkipAttentionGate(skip_channels=64, gate_channels=128, gamma_init=skip_attention_gamma_init)
            if "d2" in self.skip_attention_levels
            else None
        )

    def decoder_path_modules(self):
        return [
            self.decoder4,
            self.decoder3,
            self.decoder2,
            self.decoder1,
            self.skip_gate_d4,
            self.skip_gate_d3,
            self.skip_gate_d2,
            self.segmentation_head,
        ]

    def decode(self, x4, x3, x2, x1, x0, input_size):
        skip3 = self.skip_gate_d4(x3, x4) if self.skip_gate_d4 is not None else x3
        d4 = self.decoder4(x4, skip3)
        skip2 = self.skip_gate_d3(x2, d4) if self.skip_gate_d3 is not None else x2
        d3 = self.decoder3(d4, skip2)
        skip1 = self.skip_gate_d2(x1, d3) if self.skip_gate_d2 is not None else x1
        d2 = self.decoder2(d3, skip1)
        d1 = self.decoder1(d2, x0)
        d1 = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)
        return d4, d3, d2, d1


class TransformerSelfAttentionD4D3UNet(ResNet34UNetBaseline):
    model_variant = "tbn_d1_selfattn_d4d3"

    def __init__(
        self,
        encoder_weights=None,
        transformer_bottleneck_layers=1,
        transformer_bottleneck_heads=8,
        transformer_bottleneck_dropout=0.1,
        self_attention_levels=None,
        self_attention_heads=4,
        self_attention_dropout=0.1,
        self_attention_sr_ratios=None,
        self_attention_gamma_init=0.0,
        **_unused,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.transformer_bottleneck = TransformerBottleneck(
            channels=512,
            num_layers=int(transformer_bottleneck_layers),
            num_heads=int(transformer_bottleneck_heads),
            dropout=float(transformer_bottleneck_dropout),
        )
        self.self_attention_levels = set(self_attention_levels or ["d4", "d3"])
        sr_ratios = _self_attention_sr_ratios(self_attention_sr_ratios)
        self.self_attention_d4 = (
            SpatialReductionSelfAttention(
                channels=256,
                num_heads=int(self_attention_heads),
                dropout=float(self_attention_dropout),
                sr_ratio=int(sr_ratios.get("d4", 2)),
                gamma_init=float(self_attention_gamma_init),
            )
            if "d4" in self.self_attention_levels
            else None
        )
        self.self_attention_d3 = (
            SpatialReductionSelfAttention(
                channels=128,
                num_heads=int(self_attention_heads),
                dropout=float(self_attention_dropout),
                sr_ratio=int(sr_ratios.get("d3", 4)),
                gamma_init=float(self_attention_gamma_init),
            )
            if "d3" in self.self_attention_levels
            else None
        )

    def bottleneck_modules(self):
        return [self.center, self.transformer_bottleneck]

    def decoder_path_modules(self):
        return [
            self.decoder4,
            self.decoder3,
            self.decoder2,
            self.decoder1,
            self.self_attention_d4,
            self.self_attention_d3,
            self.segmentation_head,
        ]

    def after_center(self, x4):
        return self.transformer_bottleneck(x4)

    def decode(self, x4, x3, x2, x1, x0, input_size):
        d4 = self.decoder4(x4, x3)
        if self.self_attention_d4 is not None:
            d4 = self.self_attention_d4(d4)
        d3 = self.decoder3(d4, x2)
        if self.self_attention_d3 is not None:
            d3 = self.self_attention_d3(d3)
        d2 = self.decoder2(d3, x1)
        d1 = self.decoder1(d2, x0)
        d1 = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)
        return d4, d3, d2, d1


class TransformerSkipGateD4D3UNet(ResNet34UNetBaseline):
    model_variant = "tbn_d1_skipgate_d4d3"

    def __init__(
        self,
        encoder_weights=None,
        transformer_bottleneck_layers=1,
        transformer_bottleneck_heads=8,
        transformer_bottleneck_dropout=0.1,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
        **_unused,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.transformer_bottleneck = TransformerBottleneck(
            channels=512,
            num_layers=int(transformer_bottleneck_layers),
            num_heads=int(transformer_bottleneck_heads),
            dropout=float(transformer_bottleneck_dropout),
        )
        self.skip_attention_levels = set(skip_attention_levels or ["d4", "d3"])
        self.skip_gate_d4 = (
            SkipAttentionGate(skip_channels=256, gate_channels=512, gamma_init=skip_attention_gamma_init)
            if "d4" in self.skip_attention_levels
            else None
        )
        self.skip_gate_d3 = (
            SkipAttentionGate(skip_channels=128, gate_channels=256, gamma_init=skip_attention_gamma_init)
            if "d3" in self.skip_attention_levels
            else None
        )

    def bottleneck_modules(self):
        return [self.center, self.transformer_bottleneck]

    def decoder_path_modules(self):
        return [
            self.decoder4,
            self.decoder3,
            self.decoder2,
            self.decoder1,
            self.skip_gate_d4,
            self.skip_gate_d3,
            self.segmentation_head,
        ]

    def after_center(self, x4):
        return self.transformer_bottleneck(x4)

    def decode(self, x4, x3, x2, x1, x0, input_size):
        skip3 = self.skip_gate_d4(x3, x4) if self.skip_gate_d4 is not None else x3
        d4 = self.decoder4(x4, skip3)
        skip2 = self.skip_gate_d3(x2, d4) if self.skip_gate_d3 is not None else x2
        d3 = self.decoder3(d4, skip2)
        d2 = self.decoder2(d3, x1)
        d1 = self.decoder1(d2, x0)
        d1 = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)
        return d4, d3, d2, d1


def register_extra_combo_models():
    MODEL_REGISTRY.update(
        {
            "skipgate_d4d3d2": SkipGateD4D3D2UNet,
            "tbn_d1_selfattn_d4d3": TransformerSelfAttentionD4D3UNet,
            "tbn_d1_skipgate_d4d3": TransformerSkipGateD4D3UNet,
        }
    )
    MODEL_ALIASES.update(
        {
            "resnet34_unet_skipgate_d4d3d2": "skipgate_d4d3d2",
            "resnet34_unet_tbn_d1_selfattn_d4d3": "tbn_d1_selfattn_d4d3",
            "resnet34_unet_tbn_d1_skipgate_d4d3": "tbn_d1_skipgate_d4d3",
        }
    )
