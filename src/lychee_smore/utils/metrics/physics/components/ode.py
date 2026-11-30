import numpy as np
import torch
from torchmetrics import Metric

from ._common import collapse_to_od


class OpticalDensityError(Metric):
    """Optical-Density Error (ODE).

    Relative *per-pixel* L1 error of the optical density (light-attenuation
    mass) integrated over the whole map. It captures both macroscopic "mass
    conservation" failures -- smoke that is hallucinated or lost wholesale --
    and, crucially, spatial misplacement: mass put in the wrong location is
    penalized just as if it were missing.

    The absolute difference is taken *per pixel* before summing, then
    normalized by the GT total mass::

        ODE = sum sum|O_pred - O_GT| / max(eps, sum sum(O_GT))

    Taking the absolute value per pixel (rather than ``|sum(O_pred) -
    sum(O_GT)|``) is what makes it spatially sensitive: with the old
    total-only gap, signed per-pixel errors cancel inside the sum, so a model
    that places the correct *total* mass in the *wrong place* scored as
    perfect. By the triangle inequality the per-pixel numerator is always
    >= the total-only gap, so misplacement is no longer free. It stays a
    relative L1 mass-transport error, deliberately decoupled from PSNR's
    squared-error / pixel-alignment (dB) view.

    The per-frame numerator and denominator are accumulated separately and
    divided once at :meth:`compute`, so frames with (near-)zero GT smoke can't
    blow up a per-frame ratio.

    Only frames whose GT actually contains smoke (a non-empty mask under
    ``tau``) contribute: on smoke-free GT the denominator is ~0 and the
    relative error is undefined, so :meth:`compute` returns nan rather than
    dividing by the ``eps`` guard, which would turn any hallucinated smoke into
    a spurious huge value.

    Inputs to :meth:`update` are optical-density maps in [0, 1], shape
    (B, C, H, W); channels are averaged to a single 2D plane per sample.
    Lower is better.

    Args:
        tau: Optical-density threshold (fraction in [0, 1]) binarizing the
            smoke mask that decides whether a frame contributes. Defaults to
            0.005.
        eps: Small constant guarding the denominator against division by
            zero. Defaults to 1e-8.
    """

    higher_is_better = False
    is_differentiable = False
    full_state_update = False

    def __init__(self, tau=0.005, eps=1e-8, **kwargs):
        super().__init__(**kwargs)

        self.tau = tau
        self.eps = eps

        self.add_state("abs_gap_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("gt_total_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds, target):
        pred_np = collapse_to_od(preds)
        target_np = collapse_to_od(target)

        for pred_map, gt_map in zip(pred_np, target_np):
            # Only frames whose GT contains smoke contribute.
            if (gt_map >= self.tau).any():
                # Per-pixel absolute difference summed over the map, so
                # misplaced (not just missing) mass is penalized.
                self.abs_gap_sum += float(np.abs(pred_map - gt_map).sum())
                self.gt_total_sum += float(gt_map.sum())
                self.count += 1

    def compute(self):
        if self.count == 0:
            return torch.tensor(float('nan'))
        return self.abs_gap_sum / torch.clamp(self.gt_total_sum, min=self.eps)
