import logging
from typing import Optional, Union, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput

logger = logging.getLogger(__name__)


class ADLSTMConfig(PretrainedConfig):
    """
    Configuration class for ADLSTM model.
    """
    model_type = "adlstm"
    
    def __init__(
        self,
        image_size: int = 512,
        in_channels: int = 3,
        out_channels: int = 3,
        lstm_hiddens: list = [32, 64],
        lstm_num_layers: list = [1, 1],
        hidden_dims: list = [256, 512, 1024],
        upsample_dims: list = [128, 96, 64, 32],
        **kwargs
    ):
        self.image_size = image_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lstm_hiddens = lstm_hiddens
        self.lstm_num_layers = lstm_num_layers
        self.hidden_dims = hidden_dims
        self.upsample_dims = upsample_dims

        super().__init__(**kwargs)


class ADLSTM(PreTrainedModel):
    """
    ADLSTM model for time series to image generation.
    https://www.sciencedirect.com/science/article/pii/S1474034625000102
    """
    config_class = ADLSTMConfig
    
    def __init__(self, config: ADLSTMConfig):
        super().__init__(config)
        
        # Store config parameters
        self.config = config
        self.image_size = config.image_size
        self.in_channels = config.in_channels
        self.out_channels = config.out_channels
        self.lstm_hiddens = config.lstm_hiddens
        self.lstm_num_layers = config.lstm_num_layers
        self.hidden_dims = config.hidden_dims
        self.upsample_dims = config.upsample_dims

        # Check that image_size is divisible by 2^len
        upsample_factor = 2 ** len(self.upsample_dims)
        assert self.image_size % upsample_factor == 0, (
            f"image_size={self.image_size} must be divisible by 2^{len(self.upsample_dims)}"
            f"={upsample_factor} to match the {len(self.upsample_dims)} upsampling stages."
        )

        # Check that the last hidden dimension matches the required feature map size
        self.feature_map_size = self.image_size // upsample_factor
        required_final_dim = self.feature_map_size * self.feature_map_size
        assert self.hidden_dims[-1] == required_final_dim, (
            f"hidden_dims[-1]={self.hidden_dims[-1]} must equal "
            f"(image_size / 2^{len(self.upsample_dims)})^2 = {required_final_dim} "
            f"for image_size={self.image_size}."
        )

        # Create LSTM layers
        self.lstm_layers = nn.ModuleList()
        assert len(self.lstm_hiddens) == len(self.lstm_num_layers), "lstm_hiddens and lstm_num_layers must have the same length"

        current_input_size = self.in_channels
        for i, (h_size, n_layers) in enumerate(zip(self.lstm_hiddens, self.lstm_num_layers)):
            self.lstm_layers.append(
                nn.LSTM(
                    input_size=current_input_size,
                    hidden_size=h_size,
                    num_layers=n_layers,
                    batch_first=True
                )
            )
            current_input_size = h_size

        # Create Dense layers
        modules = []

        current_input_size = self.lstm_hiddens[-1]
        for h_size in self.hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Linear(current_input_size, h_size),
                    nn.BatchNorm1d(h_size),
                    nn.Tanh()
                )
            )
            current_input_size = h_size

        self.denses = nn.Sequential(*modules)

        # Create upsampling layers
        modules = []
        current_channels = 1
        for i, hidden_channels in enumerate(self.upsample_dims):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(current_channels, hidden_channels, kernel_size=4, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(hidden_channels),
                    nn.LeakyReLU(0.2, True),
                )
                # # More robust to avoid checkerboard artifacts
                # nn.Sequential(
                #     nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                #     nn.Conv2d(current_channels, hidden_channels, kernel_size=3, stride=1, padding=1, bias=False),
                #     nn.LeakyReLU(0.2, True),
                # )
            )
            current_channels = hidden_channels

        modules.append(
            nn.Sequential(
                nn.Conv2d(self.upsample_dims[-1], self.out_channels, kernel_size=5, stride=1, padding=2, bias=True),  # 使用5x5卷积进一步平滑
                nn.Tanh()
            )
        )

        self.upsamplers = nn.Sequential(*modules)

        self.post_init()

    def forward(
        self,
        inputs: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Union[Tuple[torch.Tensor], BaseModelOutput]:
        # inputs: (batch_size, num_sensors, sequence_length)
        x = inputs.transpose(1, 2)

        # Pass through all LSTM layers
        for lstm_layer in self.lstm_layers:
            x, _ = lstm_layer(x)

        # Get last timestep
        x = x[:, -1, :]  # (batch_size, final_lstm_hidden)

        # Pass through all Dense layers
        x = self.denses(x)

        # Reshape to (batch_size, 1, feature_map_size, feature_map_size)
        x = x.view(x.size(0), 1, self.feature_map_size, self.feature_map_size)

        # Upsampling path (outputs will be image_size × image_size)
        outputs = self.upsamplers(x)

        # Determine target size for interpolation and loss
        loss = None
        if pixel_values is not None:
            target_height = pixel_values.size(2)
            target_width = pixel_values.size(3)

            # Interpolate output to match pixel_values size if needed
            if outputs.size(2) != target_height or outputs.size(3) != target_width:
                logger.info(
                    f"Input resolution {target_height}x{target_width} doesn't match model's image_size {self.image_size}. "
                    f"Will interpolate output from {outputs.size(2)}x{outputs.size(3)} to {target_height}x{target_width}"
                )
                outputs = F.interpolate(
                    outputs,
                    size=(target_height, target_width),
                    mode='bilinear',
                    align_corners=False
                )

            # Calculate MSE loss
            loss = F.mse_loss(outputs, pixel_values)

        # Return dictionary
        return {
            'outputs': outputs,
            'loss': loss
        }