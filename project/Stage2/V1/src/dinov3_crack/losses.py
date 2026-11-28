import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses import BCEDiceLoss, get_primary_logits, prepare_logits_and_target


class DINOv3CrackLoss(nn.Module):
    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5,
        pos_weight=12.0,
        normal_fp_loss_weight=0.5,
        normal_fp_topk_ratio=0.02,
        image_gate_loss_weight=0.25,
        image_pos_weight=1.0,
    ):
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.normal_fp_loss_weight = float(normal_fp_loss_weight)
        self.normal_fp_topk_ratio = float(normal_fp_topk_ratio)
        self.use_pos_weight = pos_weight is not None
        self.register_buffer(
            "pos_weight",
            torch.tensor(1.0 if pos_weight is None else float(pos_weight), dtype=torch.float32),
        )
        self.segmentation_loss = BCEDiceLoss(
            bce_weight=bce_weight,
            dice_weight=dice_weight,
            pos_weight=pos_weight,
            normal_fp_loss_weight=normal_fp_loss_weight,
            normal_fp_topk_ratio=normal_fp_topk_ratio,
        )
        self.image_gate_loss_weight = float(image_gate_loss_weight)
        self.register_buffer("image_pos_weight", torch.tensor(float(image_pos_weight), dtype=torch.float32))

    def _prepare_valid_mask(self, valid_mask, target):
        if valid_mask is None:
            return None
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(1)
        if valid_mask.ndim != 4:
            raise ValueError(f"valid_mask must be 3D or 4D, got {tuple(valid_mask.shape)}")
        return valid_mask.to(device=target.device, dtype=target.dtype).expand_as(target)

    def _masked_dice_loss(self, logits, target, valid_mask, eps=1e-6):
        probs = torch.sigmoid(logits) * valid_mask
        target = target * valid_mask
        dims = (1, 2, 3)
        intersection = (probs * target).sum(dim=dims)
        probs_sum = probs.sum(dim=dims)
        target_sum = target.sum(dim=dims)
        dice = (2.0 * intersection + eps) / (probs_sum + target_sum + eps)
        return (1.0 - dice).mean()

    def _masked_normal_fp_loss(self, logits, target, valid_mask):
        empty_target = (target * valid_mask).sum(dim=(1, 2, 3)) <= 0.0
        if not bool(empty_target.any()):
            return logits.new_tensor(0.0)

        probs = torch.sigmoid(logits[empty_target])
        masks = valid_mask[empty_target] > 0.5
        topk_ratio = min(max(self.normal_fp_topk_ratio, 0.0), 1.0)
        losses = []
        for sample_probs, sample_mask in zip(probs, masks):
            valid_probs = sample_probs[sample_mask]
            if int(valid_probs.numel()) == 0:
                continue
            if topk_ratio <= 0.0:
                losses.append(valid_probs.mean())
            else:
                topk_count = max(1, int(round(int(valid_probs.numel()) * topk_ratio)))
                losses.append(valid_probs.topk(k=topk_count).values.mean())
        if len(losses) == 0:
            return logits.new_tensor(0.0)
        return torch.stack(losses).mean()

    def _masked_segmentation_loss(self, output, target, valid_mask):
        logits = get_primary_logits(output)
        logits, target = prepare_logits_and_target(logits, target)
        valid_mask = self._prepare_valid_mask(valid_mask, target)
        if valid_mask is None:
            return self.segmentation_loss(output, target)

        bce_kwargs = {}
        if self.use_pos_weight:
            bce_kwargs["pos_weight"] = self.pos_weight
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", **bce_kwargs)
        bce = (bce * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
        dice = self._masked_dice_loss(logits, target, valid_mask)
        loss = self.bce_weight * bce + self.dice_weight * dice
        if self.normal_fp_loss_weight > 0.0:
            loss = loss + self.normal_fp_loss_weight * self._masked_normal_fp_loss(logits, target, valid_mask)
        return loss

    def forward(self, output, target, valid_mask=None):
        loss = self._masked_segmentation_loss(output, target, valid_mask)
        if not isinstance(output, dict):
            return loss
        if self.image_gate_loss_weight <= 0.0 or "image_logits" not in output:
            return loss

        if target.ndim == 3:
            target = target.unsqueeze(1)
        if valid_mask is not None:
            valid_mask = self._prepare_valid_mask(valid_mask, target.float())
            target_for_gate = target.float() * valid_mask
        else:
            target_for_gate = target.float()
        image_target = (target_for_gate.sum(dim=(1, 2, 3)) > 0.0).float()
        image_loss = F.binary_cross_entropy_with_logits(
            output["image_logits"],
            image_target,
            pos_weight=self.image_pos_weight,
        )
        return loss + self.image_gate_loss_weight * image_loss
