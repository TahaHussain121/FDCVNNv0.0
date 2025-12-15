"""
Neural network model components for SFCW radar frequency-domain denoising.
"""

import torch
import torch.nn as nn
import logging
from typing import Dict, Tuple

from .utils import Log_Magnitude, ComplexDropout

logger = logging.getLogger(__name__)


class FrequencyConv1D(nn.Module):
    """
    Custom 1D convolution layer that operates in the frequency domain.
    
    Performs element-wise multiplication in the frequency domain,
    equivalent to convolution in the time domain for 1D signals.
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        """
        Initialize the frequency domain convolution layer.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels  
            kernel_size: Kernel size (kept for API compatibility)
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        # Complex-valued filters
        self.filters_real = nn.Parameter(torch.randn(out_channels, in_channels))
        self.filters_imag = nn.Parameter(torch.randn(out_channels, in_channels))
        
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize complex filters using uniform distribution."""
        bound = 1 / (self.in_channels ** 0.5)
        nn.init.uniform_(self.filters_real, -bound, bound)
        nn.init.uniform_(self.filters_imag, -bound, bound)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: perform frequency domain convolution.
        
        Args:
            inputs: Complex-valued input tensor (B, C, L)
            
        Returns:
            Complex-valued output after frequency domain convolution
        """
        # Create complex filters
        complex_filters = torch.complex(self.filters_real, self.filters_imag)
        
        if self.in_channels != self.out_channels:
            # Matrix multiplication for channel transformation
            inputs_reshaped = inputs.permute(0, 2, 1)  # (B, L, in_channels)
            output_reshaped = torch.matmul(inputs_reshaped, complex_filters.T)  # (B, L, out_channels)
            freq_output = output_reshaped.permute(0, 2, 1)  # (B, out_channels, L)
        else:
            # Element-wise scaling for same channel dimensions
            scaling_factors = torch.diag(complex_filters)
            freq_output = inputs * scaling_factors.unsqueeze(0).unsqueeze(-1)
            
        return freq_output


class FrequencyInstanceNorm1D(nn.Module):
    """
    Instance normalization for complex-valued 1D features.
    
    Normalizes real and imaginary parts separately to preserve
    both magnitude and phase information equally.
    """
    
    def __init__(self, num_features: int):
        """
        Initialize the frequency domain instance normalization layer.
        
        Args:
            num_features: Number of features/channels to normalize
        """
        super().__init__()
        self.num_features = num_features
        
        # Learnable complex parameters
        self.gamma = nn.Parameter(torch.ones(num_features, dtype=torch.complex64))
        self.beta = nn.Parameter(torch.zeros(num_features, dtype=torch.complex64))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Apply instance normalization to complex inputs.
        
        Normalizes real and imaginary parts separately to preserve
        both magnitude and phase information equally.
        
        Args:
            inputs: Complex input tensor (B, C, L)
            
        Returns:
            Normalized complex tensor
        """
        # Normalize real and imaginary parts independently
        real_mean = inputs.real.mean(dim=-1, keepdim=True)
        imag_mean = inputs.imag.mean(dim=-1, keepdim=True)
        
        real_var = inputs.real.var(dim=-1, keepdim=True, unbiased=False)
        imag_var = inputs.imag.var(dim=-1, keepdim=True, unbiased=False)
        
        real_norm = (inputs.real - real_mean) / torch.sqrt(real_var + 1e-5)
        imag_norm = (inputs.imag - imag_mean) / torch.sqrt(imag_var + 1e-5)
        
        freq_normalized = torch.complex(real_norm, imag_norm)
        freq_output = self.gamma.view(1, -1, 1) * freq_normalized + self.beta.view(1, -1, 1)
        return freq_output


class ResidualBlock(nn.Module):
    """
    Residual block for complex-valued 1D convolutional neural networks.
    
    Implements skip connections for better gradient flow.
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        """
        Initialize the residual block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
        """
        super().__init__()
        
        # Main path
        self.conv1 = FrequencyConv1D(in_channels, out_channels, kernel_size)
        self.bn1 = FrequencyInstanceNorm1D(out_channels)
        self.conv2 = FrequencyConv1D(out_channels, out_channels, kernel_size)
        self.bn2 = FrequencyInstanceNorm1D(out_channels)

        # Shortcut connection
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                FrequencyConv1D(in_channels, out_channels, kernel_size=1),
                FrequencyInstanceNorm1D(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through residual block.
        
        Args:
            x: Input complex tensor
            
        Returns:
            Output after residual connection
        """
        out = Log_Magnitude(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = Log_Magnitude(out)
        return out


class Net(nn.Module):
    """
    Main neural network architecture for 1D frequency domain SFCW denoising.
    
    Processes frequency domain representations of SFCW radar signals using
    complex-valued convolutions and residual connections.
    """
    
    def __init__(self, dropout_rate: float = 0.2):
        """
        Initialize the SFCW denoising network.
        
        Args:
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        logger.info(f"Initializing SFCW denoising network (dropout={dropout_rate})")
        
        # Initial convolution (1 complex channel -> 32 features)
        self.conv1 = FrequencyConv1D(1, 32, kernel_size=16)
        self.bn1 = FrequencyInstanceNorm1D(32)
 
        # Progressive residual layers 
        self.layer1 = self._make_layer(32, 32, kernel_size=8, num_blocks=2)
        self.layer2 = self._make_layer(32, 64, kernel_size=4, num_blocks=2)
        self.layer3 = self._make_layer(64, 32, kernel_size=4, num_blocks=2)
        self.layer4 = self._make_layer(32, 1, kernel_size=8, num_blocks=1)
        
        # Dropout
        self.dropout = ComplexDropout(p=dropout_rate)
        
        # Log model info
        total, trainable = self._count_params()
        logger.info(f"Model parameters: {total:,} total, {trainable:,} trainable")
    
    def _make_layer(self, in_channels: int, out_channels: int, 
                    kernel_size: int, num_blocks: int) -> nn.Sequential:
        """Create a sequence of residual blocks."""
        layers = []
        for i in range(num_blocks):
            layers.append(ResidualBlock(in_channels, out_channels, kernel_size))
            in_channels = out_channels
        return nn.Sequential(*layers)
    
    def _count_params(self) -> Tuple[int, int]:
        """
        Count model parameters.

        Returns:
            Tuple of (total_params, trainable_params)
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor (B, 2, 128) where dim 1 is [real, imag]
            
        Returns:
            Denoised output with same shape
        """
        # Convert real/imag to complex: (B, 2, 128) -> (B, 1, 128)
        x_complex = torch.complex(x[:, 0:1, :], x[:, 1:2, :])
        
        # Initial conv + norm + activation
        x = Log_Magnitude(self.bn1(self.conv1(x_complex)))
       
        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.dropout(x)
        x = self.layer4(x)
        
        # Convert back to real/imag: (B, 1, 128) -> (B, 2, 128)
        output = torch.stack([x.real.squeeze(1), x.imag.squeeze(1)], dim=1)
        
        return output
    
    def get_model_size(self) -> Dict[str, float]:
        """Get model size information."""
        total, trainable = self._count_params()
        size_mb = total * 4 / (1024 * 1024)  # Assuming float32
        
        return {
            'total_parameters': total,
            'trainable_parameters': trainable,
            'model_size_mb': size_mb
        }
    
    class NetSmall(nn.Module):
        def __init__(self, dropout_rate: float = 0.0):  # Note: dropout=0
            super().__init__()
            
            # Much smaller: 1 → 16 → 16 → 1
            self.conv1 = FrequencyConv1D(1, 16, kernel_size=16)
            self.bn1 = FrequencyInstanceNorm1D(16)
            
            self.layer1 = self._make_layer(16, 16, kernel_size=8, num_blocks=1)
            self.layer2 = self._make_layer(16, 1, kernel_size=8, num_blocks=1)
        
        def _make_layer(self, in_ch, out_ch, kernel_size, num_blocks):
            return nn.Sequential(*[
                ResidualBlock(in_ch if i == 0 else out_ch, out_ch, kernel_size)
                for i in range(num_blocks)
            ])
        
        def forward(self, x):
            x_complex = torch.complex(x[:, 0:1, :], x[:, 1:2, :])
            x = Log_Magnitude(self.bn1(self.conv1(x_complex)))
            x = self.layer1(x)
            x = self.layer2(x)
            return torch.stack([x.real.squeeze(1), x.imag.squeeze(1)], dim=1)