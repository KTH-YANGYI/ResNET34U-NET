import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNeXt50_32X4D_Weights,
    ResNet50_Weights,
    resnext50_32x4d,
    resnet50,
)

from src.models.blocks import ConvBlock, DecoderBlock, make_aux_head
from src.models.variants.context import MultiScaleContextBlock
from src.transformer_blocks import SkipAttentionGate


class GenericResNetUNet(nn.Module):
    model_variant = "generic_resnet_unet"
    encoder_factory = None
    pretrained_weights = None
    encoder_channels = (64, 256, 512, 1024, 2048)

    def __init__(self, encoder_weights=None):
        super().__init__()
        self._encoder_trainable = True

        if self.encoder_factory is None:
            raise ValueError("encoder_factory must be defined by subclasses")

        encoder = self.encoder_factory(weights=encoder_weights)
        c0, c1, c2, c3, c4 = self.encoder_channels
        self.encoder_stem = nn.Sequential(
            encoder.conv1,
            encoder.bn1,
            encoder.relu,
        )
        self.encoder_pool = encoder.maxpool
        self.encoder_layer1 = encoder.layer1
        self.encoder_layer2 = encoder.layer2
        self.encoder_layer3 = encoder.layer3
        self.encoder_layer4 = encoder.layer4

        self.center = ConvBlock(c4, 512)
        self.decoder4 = DecoderBlock(in_channels=512, skip_channels=c3, out_channels=256)
        self.decoder3 = DecoderBlock(in_channels=256, skip_channels=c2, out_channels=128)
        self.decoder2 = DecoderBlock(in_channels=128, skip_channels=c1, out_channels=64)
        self.decoder1 = DecoderBlock(in_channels=64, skip_channels=c0, out_channels=64)
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def encoder_modules(self):
        return [
            self.encoder_stem,
            self.encoder_layer1,
            self.encoder_layer2,
            self.encoder_layer3,
            self.encoder_layer4,
        ]

    def bottleneck_modules(self):
        return [self.center]

    def decoder_path_modules(self):
        return [
            self.decoder4,
            self.decoder3,
            self.decoder2,
            self.decoder1,
            self.segmentation_head,
        ]

    def decoder_modules(self):
        return self.bottleneck_modules() + self.decoder_path_modules()

    def encoder_parameters(self):
        for module in self.encoder_modules():
            yield from module.parameters()

    def decoder_parameters(self):
        for module in self.decoder_modules():
            if module is not None:
                yield from module.parameters()

    def set_encoder_trainable(self, trainable: bool):
        self._encoder_trainable = bool(trainable)
        for param in self.encoder_parameters():
            param.requires_grad = trainable

    def apply_encoder_freeze_mode(self):
        if self._encoder_trainable:
            return
        for module in self.encoder_modules():
            module.eval()

    def encode(self, x):
        x0 = self.encoder_stem(x)
        x1 = self.encoder_layer1(self.encoder_pool(x0))
        x2 = self.encoder_layer2(x1)
        x3 = self.encoder_layer3(x2)
        x4 = self.encoder_layer4(x3)
        return x0, x1, x2, x3, x4

    def after_center(self, x4):
        return x4

    def decode(self, x4, x3, x2, x1, x0, input_size):
        d4 = self.decoder4(x4, x3)
        d3 = self.decoder3(d4, x2)
        d2 = self.decoder2(d3, x1)
        d1 = self.decoder1(d2, x0)
        d1 = F.interpolate(d1, size=input_size, mode="bilinear", align_corners=False)
        return d4, d3, d2, d1

    def make_output(self, logits, d4, d3, d2, d1, input_size):
        return logits

    def forward(self, x):
        input_size = x.shape[-2:]
        x0, x1, x2, x3, x4 = self.encode(x)
        x4 = self.center(x4)
        x4 = self.after_center(x4)
        d4, d3, d2, d1 = self.decode(x4, x3, x2, x1, x0, input_size)
        logits = self.segmentation_head(d1)
        return self.make_output(logits, d4, d3, d2, d1, input_size)


class GenericResNetSkipGateUNet(GenericResNetUNet):
    def __init__(
        self,
        encoder_weights=None,
        skip_attention_levels=None,
        skip_attention_gamma_init=0.0,
    ):
        super().__init__(encoder_weights=encoder_weights)
        _, c1, c2, c3, _ = self.encoder_channels
        self.skip_attention_levels = set(skip_attention_levels or ["d4", "d3", "d2"])
        self.skip_gate_d4 = (
            SkipAttentionGate(skip_channels=c3, gate_channels=512, gamma_init=skip_attention_gamma_init)
            if "d4" in self.skip_attention_levels
            else None
        )
        self.skip_gate_d3 = (
            SkipAttentionGate(skip_channels=c2, gate_channels=256, gamma_init=skip_attention_gamma_init)
            if "d3" in self.skip_attention_levels
            else None
        )
        self.skip_gate_d2 = (
            SkipAttentionGate(skip_channels=c1, gate_channels=128, gamma_init=skip_attention_gamma_init)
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


class GenericResNetSkipGateContextUNet(GenericResNetSkipGateUNet):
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
        super().__init__(
            encoder_weights=encoder_weights,
            skip_attention_levels=skip_attention_levels,
            skip_attention_gamma_init=skip_attention_gamma_init,
        )
        self.context = MultiScaleContextBlock(
            channels=512,
            rates=context_rates,
            branch_channels=context_branch_channels,
            dropout=context_dropout,
            gamma_init=context_gamma_init,
        )

    def bottleneck_modules(self):
        return [self.center, self.context]

    def after_center(self, x4):
        return self.context(x4)


class GenericResNetSkipGateAuxUNet(GenericResNetSkipGateUNet):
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
            skip_attention_levels=skip_attention_levels,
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


class ResNet50UNet(GenericResNetUNet):
    model_variant = "resnet50_unet"
    encoder_factory = staticmethod(resnet50)
    pretrained_weights = ResNet50_Weights.DEFAULT


class ResNet50SkipGateUNet(GenericResNetSkipGateUNet):
    model_variant = "resnet50_skipgate_d4d3d2"
    encoder_factory = staticmethod(resnet50)
    pretrained_weights = ResNet50_Weights.DEFAULT


class ResNet50SkipGateContextUNet(GenericResNetSkipGateContextUNet):
    model_variant = "resnet50_skipgate_context_d4d3d2"
    encoder_factory = staticmethod(resnet50)
    pretrained_weights = ResNet50_Weights.DEFAULT


class ResNet50SkipGateAuxUNet(GenericResNetSkipGateAuxUNet):
    model_variant = "resnet50_skipgate_aux_d4d3d2"
    encoder_factory = staticmethod(resnet50)
    pretrained_weights = ResNet50_Weights.DEFAULT


class ResNeXt50UNet(GenericResNetUNet):
    model_variant = "resnext50_unet"
    encoder_factory = staticmethod(resnext50_32x4d)
    pretrained_weights = ResNeXt50_32X4D_Weights.DEFAULT


class ResNeXt50SkipGateUNet(GenericResNetSkipGateUNet):
    model_variant = "resnext50_skipgate_d4d3d2"
    encoder_factory = staticmethod(resnext50_32x4d)
    pretrained_weights = ResNeXt50_32X4D_Weights.DEFAULT
