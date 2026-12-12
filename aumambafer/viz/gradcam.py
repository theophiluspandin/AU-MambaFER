"""Spatial and temporal attribution for AU-MambaFER (doc 15, §3).

- Grad-CAM on the tokens entering the last ViT block (its norm1 output: patch tokens still reach
  the CLS token through that block's attention; at the block's output they no longer do), for one
  class logit of the full model
  (linear + anchor heads), one map per frame on the patch grid.
- Attention rollout over all ViT blocks (Abnar and Zuidema, 2020) as a second, gradient-free method.
- Apex weights alpha_t from the anchor head when the model has one.
Maps are returned at patch resolution, in [0, 1] per frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Attribution:
    gradcam: np.ndarray  # [T, g, g] in [0, 1]
    rollout: np.ndarray | None  # [T, g, g] in [0, 1]
    apex: np.ndarray | None  # [T], sums to 1
    frame_mass: np.ndarray  # [T] Grad-CAM mass per frame, sums to 1
    probs: np.ndarray  # [C] softmax of the full logits
    target: int


def _vit(model):
    return model.backbone.net


def _norm01(x: np.ndarray) -> np.ndarray:
    lo = x.min(axis=(-2, -1), keepdims=True)
    hi = x.max(axis=(-2, -1), keepdims=True)
    return (x - lo) / np.maximum(hi - lo, 1e-12)


def _grid(n_patches: int) -> int:
    g = int(round(n_patches**0.5))
    if g * g != n_patches:
        raise ValueError(f"{n_patches} patch tokens do not form a square grid")
    return g


def attribute(
    model, video: torch.Tensor, target: int | None = None, rollout: bool = True
) -> Attribution:
    """video [1, T, 3, S, S] normalised as in training; target None = predicted class."""
    vit = _vit(model)
    block = vit.blocks[-1].norm1
    prefix = getattr(vit, "num_prefix_tokens", 1)
    store: dict[str, torch.Tensor] = {}

    def keep(_m, _i, out):
        out.retain_grad()
        store["act"] = out

    handles = [block.register_forward_hook(keep)]
    attn_maps: list[torch.Tensor] = []
    fused = {}
    if rollout:
        for blk in vit.blocks:
            attn = blk.attn
            fused[attn] = attn.fused_attn
            attn.fused_attn = (
                False  # explicit softmax(QK^T), passed through attn_drop (restored below)
            )
            handles.append(
                attn.attn_drop.register_forward_hook(
                    lambda _m, _i, o: attn_maps.append(o.detach().mean(1))
                )
            )
    model.zero_grad(set_to_none=True)
    try:
        video = video.clone().requires_grad_(True)  # keeps a graph even for a frozen backbone
        out = model(video)
        logits = out.logits.float()
        probs = torch.softmax(logits, -1)[0]
        target = int(probs.argmax()) if target is None else int(target)
        logits[0, target].backward()
    finally:
        for h in handles:
            h.remove()
        for attn, flag in fused.items():
            attn.fused_attn = flag
        model.zero_grad(set_to_none=True)
    with torch.autocast(video.device.type, enabled=False):  # post-processing in fp32
        return _finish(out, store, attn_maps, probs, target, prefix)


def _finish(out, store, attn_maps, probs, target, prefix) -> Attribution:
    act, grad = store["act"].detach().float(), store["act"].grad.float()  # [T, 1+P, D]
    a, g = act[:, prefix:], grad[:, prefix:]
    weights = g.mean(dim=1, keepdim=True)  # [T, 1, D] channel importance per frame
    cam = F.relu((weights * a).sum(-1))  # [T, P]
    side = _grid(cam.shape[1])
    cam_np = cam.reshape(-1, side, side).cpu().numpy()
    mass = cam_np.reshape(len(cam_np), -1).sum(1)
    mass = mass / max(mass.sum(), 1e-12)

    roll = None
    if attn_maps:
        n = attn_maps[0].shape[-1]
        eye = torch.eye(n, device=attn_maps[0].device)
        r = eye.expand_as(attn_maps[0]).clone()
        for m in attn_maps:  # [T, N, N], heads averaged
            m = 0.5 * m.float() + 0.5 * eye
            m = m / m.sum(-1, keepdim=True)
            r = m @ r
        roll = r[:, 0, prefix:].reshape(-1, side, side).cpu().numpy()
        roll = _norm01(roll)

    apex = None
    if getattr(out, "apex_weights", None) is not None:
        apex = out.apex_weights[0].detach().float().cpu().numpy()
    return Attribution(_norm01(cam_np), roll, apex, mass, probs.detach().cpu().numpy(), target)


def upsample(maps: np.ndarray, size: int) -> np.ndarray:
    """[T, g, g] -> [T, size, size] by bilinear interpolation."""
    t = torch.from_numpy(np.ascontiguousarray(maps)).float()[:, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()
