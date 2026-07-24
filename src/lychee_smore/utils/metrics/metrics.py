import torch
from PIL import Image
from torchvision import transforms
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .physics import (
    FireSourceLocalizationAccuracy,
    SmokeFrontLocalizationError,
    OpticalDensityError,
    VisibilityError,
)


class Metrics:
    """Compute and track validation metrics using torchmetrics.

    Image-quality metrics: PSNR, SSIM, LPIPS. Physical smoke-reconstruction
    metrics (each its own torchmetrics ``Metric`` with fixed parameters):
    FSLA, SFLE, ODE, VE. The physical metrics run on the optical-density
    map, i.e. the [0, 1] normalized image (OD = pixel / 255).
    """

    def __init__(self, device='cuda'):
        """
        Args:
            device: Device used by all torchmetrics metrics.
        """
        self.device = device

        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex').to(device)

        self.fsla = FireSourceLocalizationAccuracy(d_th=2.0, meters_per_pixel=0.05, fire_rel_thresh=0.5).to(device)
        self.ode = OpticalDensityError(tau=0.005).to(device)
        self.ve = VisibilityError(od_floor=1.0 / 255.0).to(device)

        # metric instances
        self._metrics = {
            'psnr': self.psnr,
            'ssim': self.ssim,
            'lpips': self.lpips,
            'fsla': self.fsla,
            'sfle': self.sfle,
            'ode': self.ode,
            've': self.ve,
        }

    def _normalize_for_display(self, tensor):
        """Convert from [-1, 1] to [0, 1] range."""
        return (tensor + 1.0) / 2.0

    def _convert_to_tensor(self, input_data):
        """
        Convert input to tensor format.

        Args:
            input_data: Can be:
                - torch.Tensor: shape (B, C, H, W) or (C, H, W) in range [-1, 1]
                - PIL.Image: single image
                - list[PIL.Image]: list of images

        Returns:
            torch.Tensor: shape (B, C, H, W) in range [-1, 1]
        """
        # Case 1: Already a tensor
        if isinstance(input_data, torch.Tensor):
            # If 3D tensor (C, H, W), add batch dimension
            if input_data.ndim == 3:
                input_data = input_data.unsqueeze(0)
            return input_data

        # Case 2: Single PIL Image
        elif isinstance(input_data, Image.Image):
            transform = transforms.Compose([
                transforms.ToTensor(),  # Converts to [0, 1]
                transforms.Normalize([0.5], [0.5])  # Converts to [-1, 1]
            ])
            return transform(input_data).unsqueeze(0)  # Add batch dimension

        # Case 3: List of PIL Images
        elif isinstance(input_data, list) and all(isinstance(img, Image.Image) for img in input_data):
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])
            ])
            tensors = [transform(img) for img in input_data]
            return torch.stack(tensors)

        else:
            raise TypeError(
                f"Unsupported input type: {type(input_data)}. "
                "Expected torch.Tensor, PIL.Image, or list[PIL.Image]"
            )

    def update(self, pred, target):
        """
        Compute and accumulate all metrics for a batch.

        Args:
            pred: Predicted images, can be:
                - torch.Tensor: shape (B, C, H, W) or (C, H, W) in range [-1, 1]
                - PIL.Image: single image
                - list[PIL.Image]: list of images
            target: Target images, same format options as pred
        """
        pred_tensor = self._convert_to_tensor(pred).to(self.device)
        target_tensor = self._convert_to_tensor(target).to(self.device)

        # [0, 1] range for PSNR, SSIM and the optical-density physical metrics.
        pred_norm = self._normalize_for_display(pred_tensor)
        target_norm = self._normalize_for_display(target_tensor)

        self.psnr.update(pred_norm, target_norm)
        self.ssim.update(pred_norm, target_norm)
        self.lpips.update(pred_tensor, target_tensor)  # LPIPS expects [-1, 1]

        self.fsla.update(pred_norm, target_norm)
        self.sfle.update(pred_norm, target_norm)
        self.ode.update(pred_norm, target_norm)
        self.ve.update(pred_norm, target_norm)

    def compute(self):
        """Compute final metrics across all accumulated data.

        Returns a dict of metric-name -> float value.
        """
        if self.psnr.total == 0:
            return {name: float('nan') for name in self._metrics}

        return {name: metric.compute().item() for name, metric in self._metrics.items()}

    def reset(self):
        """Reset all metrics for new evaluation."""
        for metric in self._metrics.values():
            metric.reset()

    def summarize(self):
        """
        Summarize all computed metrics. Each column header is suffixed with an
        arrow marking whether the metric is better high (↑) or low (↓).
        """
        metrics = self.compute()

        title = ""
        value = ""
        for metric_name, metric_value in metrics.items():
            # Arrow derived from the metric's own higher_is_better flag.
            arrow = '↑' if self._metrics[metric_name].higher_is_better else '↓'
            header = f"{metric_name.upper()}{arrow}"
            title += f"{header:>10s}"
            value += f"{metric_value:>10.3f}"

        return title + "\n" + value
