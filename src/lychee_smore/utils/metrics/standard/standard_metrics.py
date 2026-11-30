from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .._base import BaseMetrics


class StandardMetrics(BaseMetrics):
    """Standard image-quality metrics: PSNR, SSIM and LPIPS."""

    def __init__(self, device='cuda'):
        super().__init__(device)

        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex').to(device)

        self._metrics = {
            'psnr': self.psnr,
            'ssim': self.ssim,
            'lpips': self.lpips,
        }

    def _update(self, pred_tensor, target_tensor, pred_norm, target_norm):
        self.psnr.update(pred_norm, target_norm)
        self.ssim.update(pred_norm, target_norm)
        self.lpips.update(pred_tensor, target_tensor)  # LPIPS expects [-1, 1]
