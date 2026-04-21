"""
1-D Gradient-weighted Class Activation Mapping (Grad-CAM) for ECG signals.

Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization", ICCV 2017.

Adapted here for 1-D temporal signals:
  - Target layer: last TCN conv (captures finest temporal features)
  - Gradient flows from the predicted (or specified) class score
  - Activation map is upsampled to input length via linear interpolation
  - Produces a saliency curve over the ECG beat

Usage
-----
    cam = GradCAM1D(model, target_layer=model.tcn.project[0])
    heatmap = cam(x, class_idx=2)   # shape: (B, L)
    cam.remove_hooks()
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM1D:
    """Grad-CAM for 1-D convolutional models.

    Parameters
    ----------
    model        : CardioNet instance
    target_layer : nn.Module layer to hook (must produce (B, C, L) output)
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    # ------------------------------------------------------------------
    def __call__(
        self,
        x: torch.Tensor,
        class_idx: int | None = None,
    ) -> np.ndarray:
        """Compute Grad-CAM heatmaps.

        Parameters
        ----------
        x         : (B, 1, L)  input ECG beat (on the same device as model)
        class_idx : class to explain. None → argmax of prediction.

        Returns
        -------
        heatmaps : (B, L)  values in [0, 1], upsampled to input length
        """
        self.model.eval()
        x = x.requires_grad_(True)

        logits = self.model(x)                   # (B, C)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).mode().values.item())

        self.model.zero_grad()
        score = logits[:, class_idx].sum()
        score.backward()

        # activations: (B, C_feat, L_feat)
        acts = self._activations.detach()        # type: ignore[union-attr]
        grads = self._gradients.detach()         # type: ignore[union-attr]

        # Global-average-pool the gradients → channel importance weights
        weights = grads.mean(dim=-1, keepdim=True)   # (B, C_feat, 1)

        # Weighted combination of activation maps
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (B, 1, L_feat)
        cam = F.relu(cam)

        # Upsample to input length
        cam = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False)
        cam = cam.squeeze(1).cpu().numpy()       # (B, L)

        # Normalize each sample to [0, 1]
        cam_min = cam.min(axis=1, keepdims=True)
        cam_max = cam.max(axis=1, keepdims=True)
        denom = np.where(cam_max - cam_min < 1e-8, 1.0, cam_max - cam_min)
        cam = (cam - cam_min) / denom

        return cam

    def remove_hooks(self) -> None:
        """Detach forward and backward hooks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    # ------------------------------------------------------------------
    def _save_activation(self, _, __, output):
        self._activations = output

    def _save_gradient(self, _, __, grad_output):
        self._gradients = grad_output[0]
