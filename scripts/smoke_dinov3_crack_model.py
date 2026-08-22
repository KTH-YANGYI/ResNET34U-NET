import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.dinov3_crack import DINOv3CrackLoss, build_dinov3_crack_model  # noqa: E402


def main():
    cfg = {
        "dinov3_backend": "mock",
        "dinov3_model_name": "dinov3_vitb16",
        "dinov3_feature_dim": 64,
        "dinov3_feature_layers": [0, 1, 2, 3],
        "dinov3_patch_size": 16,
        "dinov3_freeze_backbone": True,
        "dinov3_decoder": "fpn",
        "dinov3_decoder_channels": 32,
        "dinov3_image_gate": True,
        "dinov3_image_gate_loss_weight": 0.25,
    }
    model = build_dinov3_crack_model(cfg)
    images = torch.randn(2, 3, 128, 160)
    masks = torch.zeros(2, 1, 128, 160)
    masks[0, :, 32:64, 48:96] = 1.0
    output = model(images)
    loss = DINOv3CrackLoss(pos_weight=2.0)(output, masks)
    print("logits", tuple(output["logits"].shape))
    print("image_logits", tuple(output["image_logits"].shape))
    print("loss", float(loss.detach()))


if __name__ == "__main__":
    main()
