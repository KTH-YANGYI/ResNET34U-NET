import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import make_aux_head
from src.models.resnet34_unet_baseline import ResNet34UNetBaseline
from src.transformer_blocks import SkipAttentionGate


class MultiScaleContextBlock(nn.Module):
    def __init__(
        self,
        channels=512,
        rates=None,
        branch_channels=None,
        dropout=0.1,
        gamma_init=0.0,
    ):
        super().__init__()
        channels = int(channels)
        rates = [int(rate) for rate in (rates or [1, 2, 4, 8])]
        if len(rates) == 0:
            raise ValueError("context rates must not be empty")
        if branch_channels is None:
            branch_channels = max(64, channels // len(rates))
        branch_channels = int(branch_channels)

        branches = []
        for rate in rates:
            if rate <= 1:
                branches.append(
                    nn.Sequential(
                        nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
                        nn.BatchNorm2d(branch_channels),
                        nn.ReLU(inplace=True),
                    )
                )
            else:
                branches.append(
                    nn.Sequential(
                        nn.Conv2d(
                            channels,
                            branch_channels,
                            kernel_size=3,
                            padding=rate,
                            dilation=rate,
                            bias=False,
                        ),
                        nn.BatchNorm2d(branch_channels),
                        nn.ReLU(inplace=True),
                    )
                )

        self.branches = nn.ModuleList(branches)
        self.project = nn.Sequential(
            nn.Conv2d(branch_channels * len(branches), channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(float(dropout)),
        )
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, x):
        context = torch.cat([branch(x) for branch in self.branches], dim=1)
        return x + self.gamma * self.project(context)


class SkipGateContextUNet(ResNet34UNetBaseline):
    model_variant = "skipgate_context_d4d3d2"

    def __init__(
        self,
        encoder_weights=None,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
        context_rates=None,
        context_branch_channels=None,
        context_dropout=0.1,
        context_gamma_init=0.0,
    ):
        super().__init__(encoder_weights=encoder_weights)
        self.skip_attention_levels = set(skip_attention_levels or ["d4", "d3", "d2"])
        self.context = MultiScaleContextBlock(
            channels=512,
            rates=context_rates,
            branch_channels=context_branch_channels,
            dropout=context_dropout,
            gamma_init=context_gamma_init,
        )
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

    def bottleneck_modules(self):
        return [self.center, self.context]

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

    def after_center(self, x4):
        return self.context(x4)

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


class SkipGateContextAuxUNet(SkipGateContextUNet):
    model_variant = "skipgate_context_aux_d4d3d2"

    def __init__(
        self,
        encoder_weights=None,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
        context_rates=None,
        context_branch_channels=None,
        context_dropout=0.1,
        context_gamma_init=0.0,
        deep_supervision=False,
        boundary_aux=False,
    ):
        super().__init__(
            encoder_weights=encoder_weights,
            skip_attention_levels=skip_attention_levels,
            skip_attention_gamma_init=skip_attention_gamma_init,
            context_rates=context_rates,
            context_branch_channels=context_branch_channels,
            context_dropout=context_dropout,
            context_gamma_init=context_gamma_init,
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
