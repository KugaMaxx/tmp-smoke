import numpy as np
import torch
from torchmetrics import Metric

from ._common import collapse_to_od, _locate_fire_source


def _max_spread(mask, source):
    """Max Euclidean distance (in pixels) from ``source`` to any True pixel.

    Args:
        mask: 2D boolean smoke mask.
        source: (row, col) float coordinates of the fire source.

    Returns:
        Max spread distance in pixels, or 0.0 if the mask is empty.
    """
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return 0.0
    dr = rows - source[0]
    dc = cols - source[1]
    return float(np.sqrt(dr ** 2 + dc ** 2).max())


class SmokeFrontLocalizationError(Metric):
    """Smoke-Front Localization Error (SFLE).

    Absolute difference between how far the *predicted* smoke front and the
    *ground-truth* smoke front have spread from the true fire source
    ``L_GT``::

        SFLE = | max_{p in S_pred} ||p - L_GT||_2
                - max_{q in S_GT}  ||q - L_GT||_2 |

    Both maxima are measured from the same anchor ``L_GT`` (the GT fire
    source), so the metric reflects reach relative to a fixed reference rather
    than each front's own centroid. The optical-density map is binarized with
    an optical-density threshold ``tau`` (5%) to form the smoke mask
    ``S = {pixels with OD >= tau}``; the front's spread is the farthest such
    pixel from ``L_GT``. The result is reported in meters via
    ``meters_per_pixel``.

    Per-frame absolute errors and the contributing frame count are accumulated
    separately, so :meth:`compute` returns the mean SFLE over all frames that
    had GT smoke.

    Only frames whose GT actually contains smoke (a non-empty mask under
    ``tau``) contribute; on smoke-free GT the front is undefined. If no frame
    contributes, :meth:`compute` returns nan.

    Inputs to :meth:`update` are optical-density maps in [0, 1], shape
    (B, C, H, W); channels are averaged to a single 2D plane per sample.
    Lower is better.

    Args:
        tau: Optical-density threshold (fraction in [0, 1]) binarizing the
            smoke mask whose farthest pixel from ``L_GT`` defines the front.
            Defaults to 0.05.
        meters_per_pixel: Physical size of one pixel in meters, converting the
            pixel spread difference to meters. Defaults to 0.05.
        fire_rel_thresh: Fraction of the per-frame peak used to threshold the
            fire blob when locating ``L_GT`` (the GT fire source). Defaults to
            0.5. Kept consistent with FSLA's source localization.
    """

    higher_is_better = False
    is_differentiable = False
    full_state_update = False

    def __init__(self, tau=0.05, meters_per_pixel=0.05, fire_rel_thresh=0.5, **kwargs):
        super().__init__(**kwargs)

        self.tau = tau
        self.meters_per_pixel = meters_per_pixel
        self.fire_rel_thresh = fire_rel_thresh

        self.add_state("abs_err_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds, target):
        pred_np = collapse_to_od(preds)
        target_np = collapse_to_od(target)

        for pred_map, gt_map in zip(pred_np, target_np):
            gt_mask = gt_map >= self.tau
            # Only frames whose GT contains smoke contribute.
            if not gt_mask.any():
                continue

            # Anchor: the GT fire source, located the same way as FSLA.
            l_gt = _locate_fire_source(gt_map, self.fire_rel_thresh)

            pred_mask = pred_map >= self.tau
            spread_pred = _max_spread(pred_mask, l_gt)
            spread_gt = _max_spread(gt_mask, l_gt)

            err_m = abs(spread_pred - spread_gt) * self.meters_per_pixel
            self.abs_err_sum += err_m
            self.count += 1

    def compute(self):
        if self.count == 0:
            return torch.tensor(float('nan'))
        return self.abs_err_sum / self.count.float()
