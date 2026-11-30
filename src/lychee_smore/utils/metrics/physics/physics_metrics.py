from .._base import BaseMetrics
from .components import (
    FireSourceLocalizationAccuracy,
    OpticalDensityError,
    VisibilityError,
)


class PhysicsMetrics(BaseMetrics):
    """Physically meaningful smoke metrics: FSLA, ODE and VE."""

    def __init__(self, device='cuda'):
        super().__init__(device)

        self.fsla = FireSourceLocalizationAccuracy(d_th=2.0, meters_per_pixel=0.05, fire_rel_thresh=0.5).to(device)
        self.ode = OpticalDensityError(tau=0.005).to(device)
        self.ve = VisibilityError(od_floor=1.0 / 255.0).to(device)

        self._metrics = {
            'fsla': self.fsla,
            'ode': self.ode,
            've': self.ve,
        }

    def _update(self, pred_tensor, target_tensor, pred_norm, target_norm):
        # Optical-density metrics work on the [0, 1] range.
        self.fsla.update(pred_norm, target_norm)
        self.ode.update(pred_norm, target_norm)
        self.ve.update(pred_norm, target_norm)
