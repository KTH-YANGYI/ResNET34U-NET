import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import make_aux_head
from src.models.resnet34_unet_baseline import ResNet34UNetBaseline
from src.prototype_memory import load_prototype_bank
from src.transformer_blocks import (
    PrototypeCrossAttention,
    SkipAttentionGate,
    SkipCrossAttentionGate,
    SpatialReductionSelfAttention,
    TransformerBottleneck,
)


class TransformerBottleneckUNet(ResNet34UNetBaseline):
    model_variant = "tbn_d1"

    def __init__(
        self,
        encoder_weights=None,
        transformer_bottleneck_layers=1,
        transformer_bottleneck_heads=8,
        transformer_bottleneck_dropout=0.1,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.transformer_bottleneck = TransformerBottleneck(
            channels=512,
            num_layers=int(transformer_bottleneck_layers),
            num_heads=int(transformer_bottleneck_heads),
            dropout=float(transformer_bottleneck_dropout),
        )

    def bottleneck_modules(self):
        return [self.center, self.transformer_bottleneck]

    def after_center(self, x4):
        return self.transformer_bottleneck(x4)


class TransformerPrototypeUNet(ResNet34UNetBaseline):
    model_variant = "tbn_d1_hnproto"

    def __init__(
        self,
        encoder_weights=None,
        transformer_bottleneck_layers=1,
        transformer_bottleneck_heads=8,
        transformer_bottleneck_dropout=0.1,
        prototype_bank_path="",
        prototype_attention_heads=8,
        prototype_attention_dropout=0.1,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.transformer_bottleneck = TransformerBottleneck(
            channels=512,
            num_layers=int(transformer_bottleneck_layers),
            num_heads=int(transformer_bottleneck_heads),
            dropout=float(transformer_bottleneck_dropout),
        )
        bank = load_prototype_bank(prototype_bank_path, map_location="cpu")
        self.prototype_attention = PrototypeCrossAttention(
            pos_prototypes=bank["pos_prototypes"],
            neg_prototypes=bank["neg_prototypes"],
            channels=512,
            num_heads=int(prototype_attention_heads),
            dropout=float(prototype_attention_dropout),
        )

    def bottleneck_modules(self):
        return [self.center, self.transformer_bottleneck, self.prototype_attention]

    def after_center(self, x4):
        x4 = self.transformer_bottleneck(x4)
        return self.prototype_attention(x4)


class SkipGateUNet(ResNet34UNetBaseline):
    model_variant = "skipgate_d4d3"

    def __init__(
        self,
        encoder_weights=None,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
    ):
        super().__init__(encoder_weights=encoder_weights)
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
        d1 = F.interpolate(
            d1,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        return d4, d3, d2, d1


class SkipGateAuxUNet(SkipGateUNet):
    model_variant = "skipgate_aux_d4d3d2"

    def __init__(
        self,
        encoder_weights=None,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
        deep_supervision=False,
        boundary_aux=False,
    ):
        super().__init__(
            encoder_weights=encoder_weights,
            skip_attention_levels=skip_attention_levels or ["d4", "d3", "d2"],
            skip_attention_gamma_init=skip_attention_gamma_init,
        )
        self.deep_supervision = bool(deep_supervision)
        self.boundary_aux = bool(boundary_aux)
        self.deep_supervision_heads = (
            nn.ModuleList([make_aux_head(256), make_aux_head(128), make_aux_head(64)])
            if self.deep_supervision
            else nn.ModuleList()
        )
        self.boundary_head = make_aux_head(64, mid_channels=16) if self.boundary_aux else None

    def decoder_path_modules(self):
        modules = super().decoder_path_modules()
        modules.append(self.deep_supervision_heads)
        if self.boundary_head is not None:
            modules.append(self.boundary_head)
        return modules

    def make_output(self, logits, d4, d3, d2, d1, input_size):
        if not self.deep_supervision and not self.boundary_aux:
            return logits

        output = {"logits": logits}
        if self.deep_supervision:
            aux_logits = []
            for head, features in zip(self.deep_supervision_heads, [d4, d3, d2]):
                aux_logits.append(
                    F.interpolate(
                        head(features),
                        size=input_size,
                        mode="bilinear",
                        align_corners=False,
                    )
                )
            output["aux_logits"] = aux_logits

        if self.boundary_aux and self.boundary_head is not None:
            output["boundary_logits"] = self.boundary_head(d1)

        return output


class SkipCrossAttentionUNet(ResNet34UNetBaseline):
    model_variant = "skipxattn_d4d3"

    def __init__(
        self,
        encoder_weights=None,
        skip_cross_attention_levels=None,
        skip_cross_attention_heads=4,
        skip_cross_attention_dropout=0.1,
        skip_cross_attention_query_sr_ratios=None,
        skip_cross_attention_kv_sr_ratios=None,
        skip_cross_attention_gamma_init=0.0,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.skip_cross_attention_levels = set(skip_cross_attention_levels or ["d4", "d3"])
        query_sr_ratios = skip_cross_attention_query_sr_ratios or {"d4": 2, "d3": 4, "d2": 8}
        kv_sr_ratios = skip_cross_attention_kv_sr_ratios or {"d4": 1, "d3": 2, "d2": 4}

        self.skip_xattn_d4 = (
            SkipCrossAttentionGate(
                skip_channels=256,
                gate_channels=512,
                num_heads=int(skip_cross_attention_heads),
                dropout=float(skip_cross_attention_dropout),
                query_sr_ratio=int(query_sr_ratios.get("d4", 2)),
                kv_sr_ratio=int(kv_sr_ratios.get("d4", 1)),
                gamma_init=float(skip_cross_attention_gamma_init),
            )
            if "d4" in self.skip_cross_attention_levels
            else None
        )
        self.skip_xattn_d3 = (
            SkipCrossAttentionGate(
                skip_channels=128,
                gate_channels=256,
                num_heads=int(skip_cross_attention_heads),
                dropout=float(skip_cross_attention_dropout),
                query_sr_ratio=int(query_sr_ratios.get("d3", 4)),
                kv_sr_ratio=int(kv_sr_ratios.get("d3", 2)),
                gamma_init=float(skip_cross_attention_gamma_init),
            )
            if "d3" in self.skip_cross_attention_levels
            else None
        )
        self.skip_xattn_d2 = (
            SkipCrossAttentionGate(
                skip_channels=64,
                gate_channels=128,
                num_heads=int(skip_cross_attention_heads),
                dropout=float(skip_cross_attention_dropout),
                query_sr_ratio=int(query_sr_ratios.get("d2", 8)),
                kv_sr_ratio=int(kv_sr_ratios.get("d2", 4)),
                gamma_init=float(skip_cross_attention_gamma_init),
            )
            if "d2" in self.skip_cross_attention_levels
            else None
        )

    def decoder_path_modules(self):
        return [
            self.decoder4,
            self.decoder3,
            self.decoder2,
            self.decoder1,
            self.skip_xattn_d4,
            self.skip_xattn_d3,
            self.skip_xattn_d2,
            self.segmentation_head,
        ]

    def decode(self, x4, x3, x2, x1, x0, input_size):
        skip3 = self.skip_xattn_d4(x3, x4) if self.skip_xattn_d4 is not None else x3
        d4 = self.decoder4(x4, skip3)
        skip2 = self.skip_xattn_d3(x2, d4) if self.skip_xattn_d3 is not None else x2
        d3 = self.decoder3(d4, skip2)
        skip1 = self.skip_xattn_d2(x1, d3) if self.skip_xattn_d2 is not None else x1
        d2 = self.decoder2(d3, skip1)
        d1 = self.decoder1(d2, x0)
        d1 = F.interpolate(
            d1,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        return d4, d3, d2, d1


class DecoderSelfAttentionUNet(ResNet34UNetBaseline):
    model_variant = "selfattn_d4d3"

    def __init__(
        self,
        encoder_weights=None,
        self_attention_levels=None,
        self_attention_heads=4,
        self_attention_dropout=0.1,
        self_attention_sr_ratios=None,
        self_attention_gamma_init=0.0,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.self_attention_levels = set(self_attention_levels or ["d4", "d3"])
        sr_ratios = self_attention_sr_ratios or {"d4": 2, "d3": 4}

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

    def decode(self, x4, x3, x2, x1, x0, input_size):
        d4 = self.decoder4(x4, x3)
        if self.self_attention_d4 is not None:
            d4 = self.self_attention_d4(d4)

        d3 = self.decoder3(d4, x2)
        if self.self_attention_d3 is not None:
            d3 = self.self_attention_d3(d3)

        d2 = self.decoder2(d3, x1)
        d1 = self.decoder1(d2, x0)
        d1 = F.interpolate(
            d1,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        return d4, d3, d2, d1


class TransformerSelfAttentionUNet(DecoderSelfAttentionUNet):
    """Transformer bottleneck plus decoder d4/d3 self-attention (M8)."""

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
    ):
        super().__init__(
            encoder_weights=encoder_weights,
            self_attention_levels=self_attention_levels,
            self_attention_heads=self_attention_heads,
            self_attention_dropout=self_attention_dropout,
            self_attention_sr_ratios=self_attention_sr_ratios,
            self_attention_gamma_init=self_attention_gamma_init,
        )
        self.transformer_bottleneck = TransformerBottleneck(
            channels=512,
            num_layers=int(transformer_bottleneck_layers),
            num_heads=int(transformer_bottleneck_heads),
            dropout=float(transformer_bottleneck_dropout),
        )

    def bottleneck_modules(self):
        return [self.center, self.transformer_bottleneck]

    def after_center(self, x4):
        return self.transformer_bottleneck(x4)


class TransformerSkipGateUNet(SkipGateUNet):
    """Transformer bottleneck plus decoder d4/d3 skip gates (M9)."""

    model_variant = "tbn_d1_skipgate_d4d3"

    def __init__(
        self,
        encoder_weights=None,
        transformer_bottleneck_layers=1,
        transformer_bottleneck_heads=8,
        transformer_bottleneck_dropout=0.1,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
    ):
        super().__init__(
            encoder_weights=encoder_weights,
            skip_attention_levels=skip_attention_levels,
            skip_attention_gamma_init=skip_attention_gamma_init,
        )
        self.transformer_bottleneck = TransformerBottleneck(
            channels=512,
            num_layers=int(transformer_bottleneck_layers),
            num_heads=int(transformer_bottleneck_heads),
            dropout=float(transformer_bottleneck_dropout),
        )

    def bottleneck_modules(self):
        return [self.center, self.transformer_bottleneck]

    def after_center(self, x4):
        return self.transformer_bottleneck(x4)
