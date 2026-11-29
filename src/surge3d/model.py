"""3D U-Net, segmentation loss, sliding-window inference, checkpoint loading."""
import contextlib

import torch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.networks.nets import UNet


def make_model(device="cpu"):
    return UNet(spatial_dims=3, in_channels=1, out_channels=3, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, norm="instance").to(device)


def make_seg_loss():
    return DiceCELoss(to_onehot_y=True, softmax=True, lambda_ce=1.0, lambda_dice=1.0)


def is_cuda(device):
    return torch.device(device).type == "cuda"


def amp_ctx(device):
    """fp16 autocast on GPU (as in the notebook); plain fp32 on CPU."""
    return torch.autocast("cuda", dtype=torch.float16) if is_cuda(device) else contextlib.nullcontext()


@torch.no_grad()
def infer_probs(model, img, patch, device):
    """img: (1,1,D,H,W) on `device` -> softmax probabilities (3,D,H,W)."""
    with amp_ctx(device):
        logits = sliding_window_inference(img, (patch, patch, patch), 4, model, overlap=0.5, mode="gaussian")
    return torch.softmax(logits.float(), 1)[0]


def load_weights(model, path, device="cpu"):
    """Accepts best.pt (a bare state_dict) or last.pt (dict with a 'model' key). Strict load."""
    try:
        ck = torch.load(path, map_location=device, weights_only=True)
    except Exception:  # last.pt holds python floats in its log; fall back for files you trust
        ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd)
    return model
