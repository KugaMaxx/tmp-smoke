import numpy as np
import torch
from torchmetrics import Metric

from ._common import collapse_to_od


class VisibilityError(Metric):
    """Visibility Error (VE).

    Per-pixel RMSE between the prediction's and the ground truth's visibility
    maps, where visibility is derived from optical density via
    ``v = 3 / (2.3 * OD)`` (meters)::

        v(O)  = 3 / (2.3 * max(O, od_floor))
        VE    = sqrt( (1 / N) * sum (v(O_pred) - v(O_GT))^2 )

    where ``N`` is the total pixel count over all frames. Since ``v`` diverges
    as ``OD -> 0``, the optical density is floored at ``od_floor`` (the
    smallest nonzero OD an 8-bit image can represent, ``1/255``) before
    conversion, which caps visibility at ~334 m and keeps the RMSE finite on
    smoke-free pixels.

    Like the other optical-density metrics, VE is decoupled from PSNR's
    per-pixel alignment view. Squared visibility errors and the contributing
    pixel count are accumulated separately, so the RMSE is formed once over
    every pixel of every frame at :meth:`compute`.

    Inputs to :meth:`update` are optical-density maps in [0, 1], shape
    (B, C, H, W); channels are averaged to a single 2D plane per sample.
    Lower is better.

    Args:
        od_floor: Optical density is floored at this value before
            ``v = 3 / (2.3 * OD)``, so the visibility of (near-)smoke-free
            pixels stays finite (~334 m) instead of diverging as ``OD -> 0``.
            Defaults to ``1/255`` (smallest nonzero OD an 8-bit image holds).
    """

    higher_is_better = False
    is_differentiable = False
    full_state_update = False

    def __init__(self, od_floor=1.0 / 255.0, **kwargs):
        super().__init__(**kwargs)

        self.od_floor = od_floor

        self.add_state("sq_error_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("element_count", default=torch.tensor(0), dist_reduce_fx="sum")

    def _visibility(self, od_map):
        od = np.maximum(od_map, self.od_floor)
        return 3.0 / (2.3 * od)

    def update(self, preds, target):
        pred_np = collapse_to_od(preds)
        target_np = collapse_to_od(target)

        sq_err = (self._visibility(pred_np) - self._visibility(target_np)) ** 2
        self.sq_error_sum += float(sq_err.sum())
        self.element_count += int(sq_err.size)

    def compute(self):
        if self.element_count == 0:
            return torch.tensor(float('nan'))
        return torch.sqrt(self.sq_error_sum / self.element_count.float())
