import numpy as np
import torch
from torchmetrics import Metric

from ._common import collapse_to_od, _locate_fire_source


class FireSourceLocalizationAccuracy(Metric):
    """Fire-Source Localization Accuracy (FSLA).

    Fraction of samples whose predicted fire source ``L_pred`` lies within a
    distance tolerance ``d_th`` (meters) of the ground-truth fire source
    ``L_GT``. Single-flame case: both sources are the intensity-weighted
    centroid of the bright fire blob of their optical-density map::

        FSLA = (1 / N) * sum 1[ ||L_pred - L_GT||_2 * meters_per_pixel <= d_th ]

    where ``N`` is the number of samples and ``1[.]`` is the indicator that
    counts a sample as a hit when its source-localization distance (in meters)
    falls within the tolerance ``d_th``.

    Inputs to :meth:`update` are optical-density maps in [0, 1], shape
    (B, C, H, W); channels are averaged to a single 2D plane per sample.
    Higher is better.

    Args:
        d_th: Distance tolerance (meters) for a predicted source to count as a
            hit. Defaults to 2.0.
        meters_per_pixel: Physical size of one pixel in meters, converting a
            pixel distance to meters. Defaults to 0.05.
        fire_rel_thresh: Fraction of the per-frame peak used to threshold the
            fire blob when locating the source (kept pixels form the blob whose
            intensity-weighted centroid is the source). Defaults to 0.5.
    """

    higher_is_better = True
    is_differentiable = False
    full_state_update = False

    def __init__(self, d_th=2.0, meters_per_pixel=0.05, fire_rel_thresh=0.5, **kwargs):
        super().__init__(**kwargs)

        self.d_th = d_th
        self.meters_per_pixel = meters_per_pixel
        self.fire_rel_thresh = fire_rel_thresh

        self.add_state("hits", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds, target):
        pred_np = collapse_to_od(preds)
        target_np = collapse_to_od(target)

        for pred_map, gt_map in zip(pred_np, target_np):
            l_gt = _locate_fire_source(gt_map, self.fire_rel_thresh)
            l_pred = _locate_fire_source(pred_map, self.fire_rel_thresh)

            dr = l_pred[0] - l_gt[0]
            dc = l_pred[1] - l_gt[1]
            dist_m = float(np.sqrt(dr ** 2 + dc ** 2)) * self.meters_per_pixel
            self.hits += int(dist_m <= self.d_th)
            self.total += 1

    def compute(self):
        if self.total == 0:
            return torch.tensor(float('nan'))
        return self.hits.float() / self.total
