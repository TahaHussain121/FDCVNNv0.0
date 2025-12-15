"""
Simple CNN model for magnitude-only denoising of SFCW radar signals.
"""

import torch
import torch.nn as nn
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)


class SimpleMagnitudeCNN(nn.Module):
    """
    Simple CNN for denoising magnitude-only SFCW radar signals.
    
    This model takes only the magnitude of complex signals as input
    and outputs denoised magnitude values.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: List[int] = [32, 64, 32, 16],
        kernel_sizes: List[int] = [3, 3, 3, 3],
        dropout_rate: float = 0.2
    ):
        """
        Initialize the simple magnitude CNN.
        
        Args:
            input_channels: Number of input channels (1 for magnitude only)
            hidden_channels: List of hidden channel sizes for each layer
            kernel_sizes: List of kernel sizes for each layer
            dropout_rate: Dropout rate for regularization
        """
        super().__init__()
        
        logger.info(f"Initializing SimpleMagnitudeCNN")
        logger.info(f"Hidden channels: {hidden_channels}")
        logger.info(f"Kernel sizes: {kernel_sizes}")
        logger.info(f"Dropout rate: {dropout_rate}")
        
        if len(hidden_channels) != len(kernel_sizes):
            raise ValueError("hidden_channels and kernel_sizes must have the same length")
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_sizes = kernel_sizes
        self.dropout_rate = dropout_rate
        
        # Build the encoder-decoder architecture
        self.encoder = self._build_encoder()
        self.decoder = self._build_decoder()
        self.dropout = nn.Dropout1d(p=dropout_rate)
        
        # Initialize weights
        self._initialize_weights()
        
        # Log model info
        total, trainable = self._count_params()
        logger.info(f"Model parameters: {total:,} total, {trainable:,} trainable")
    
    def _build_encoder(self) -> nn.ModuleList:
        """Build the encoder layers."""
        layers = nn.ModuleList()
        
        in_channels = self.input_channels
        for i, (out_channels, kernel_size) in enumerate(zip(self.hidden_channels[:len(self.hidden_channels)//2], 
                                                           self.kernel_sizes[:len(self.kernel_sizes)//2])):
            layer = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True)
            )
            layers.append(layer)
            in_channels = out_channels
            
        return layers
    
    def _build_decoder(self) -> nn.ModuleList:
        """Build the decoder layers."""
        layers = nn.ModuleList()
        
        # Start from the middle of hidden_channels and work backwards
        decoder_channels = self.hidden_channels[len(self.hidden_channels)//2:]
        decoder_kernels = self.kernel_sizes[len(self.kernel_sizes)//2:]
        
        in_channels = self.hidden_channels[len(self.hidden_channels)//2 - 1]  # Last encoder channel
        
        for i, (out_channels, kernel_size) in enumerate(zip(decoder_channels, decoder_kernels)):
            layer = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True)
            )
            layers.append(layer)
            in_channels = out_channels
        
        # Final layer to output single channel (magnitude)
        final_layer = nn.Sequential(
            nn.Conv1d(in_channels, 1, 1),  # 1x1 conv for final output
            nn.Sigmoid()  # Ensure positive magnitude output
        )
        layers.append(final_layer)
        
        return layers
    
    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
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
            x: Input tensor (B, 1, 128) - magnitude only
            
        Returns:
            Denoised magnitude output (B, 1, 128)
        """
        # Store skip connections for potential future use
        skip_connections = []
        
        # Encoder path
        for layer in self.encoder:
            x = layer(x)
            skip_connections.append(x)
        
        # Apply dropout in the bottleneck
        x = self.dropout(x)
        
        # Decoder path
        for layer in self.decoder:
            x = layer(x)
        
        return x
    
    def get_model_size(self) -> Dict[str, float]:
        """Get model size information."""
        total, trainable = self._count_params()
        size_mb = total * 4 / (1024 * 1024)  # Assuming float32
        
        return {
            'total_parameters': total,
            'trainable_parameters': trainable,
            'model_size_mb': size_mb
        }


class SimpleResidualBlock(nn.Module):
    """Simple residual block for magnitude CNN."""
    
    def __init__(self, channels: int, kernel_size: int = 3):
        """
        Initialize residual block.
        
        Args:
            channels: Number of channels
            kernel_size: Kernel size for convolutions
        """
        super().__init__()
        
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size//2)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        residual = x
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += residual
        out = self.relu(out)
        
        return out


class SimpleMagnitudeCNNWithResidual(SimpleMagnitudeCNN):
    """
    Enhanced version with residual connections.
    """
    
    def __init__(
        self,
        input_channels: int = 1,
        hidden_channels: List[int] = [32, 64, 32, 16],
        kernel_sizes: List[int] = [3, 3, 3, 3],
        dropout_rate: float = 0.2,
        num_residual_blocks: int = 2
    ):
        """
        Initialize the enhanced magnitude CNN with residual blocks.
        
        Args:
            input_channels: Number of input channels (1 for magnitude only)
            hidden_channels: List of hidden channel sizes for each layer
            kernel_sizes: List of kernel sizes for each layer
            dropout_rate: Dropout rate for regularization
            num_residual_blocks: Number of residual blocks to add
        """
        # Initialize the parent class without calling _build methods yet
        nn.Module.__init__(self)
        
        logger.info(f"Initializing SimpleMagnitudeCNNWithResidual")
        logger.info(f"Hidden channels: {hidden_channels}")
        logger.info(f"Residual blocks: {num_residual_blocks}")
        
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_sizes = kernel_sizes
        self.dropout_rate = dropout_rate
        self.num_residual_blocks = num_residual_blocks
        
        # Build the enhanced architecture
        self.encoder = self._build_encoder()
        self.residual_blocks = self._build_residual_blocks()
        self.decoder = self._build_decoder()
        self.dropout = nn.Dropout1d(p=dropout_rate)
        
        # Initialize weights
        self._initialize_weights()
        
        # Log model info
        total, trainable = self._count_params()
        logger.info(f"Model parameters: {total:,} total, {trainable:,} trainable")
    
    def _build_residual_blocks(self) -> nn.ModuleList:
        """Build residual blocks for the bottleneck."""
        layers = nn.ModuleList()
        
        # Use the max channel size for residual blocks
        channels = max(self.hidden_channels)
        
        for _ in range(self.num_residual_blocks):
            layers.append(SimpleResidualBlock(channels, kernel_size=3))
        
        return layers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Enhanced forward pass with residual blocks.
        
        Args:
            x: Input tensor (B, 1, 128) - magnitude only
            
        Returns:
            Denoised magnitude output (B, 1, 128)
        """
        # Encoder path
        for layer in self.encoder:
            x = layer(x)
        
        # Residual blocks in bottleneck
        for res_block in self.residual_blocks:
            x = res_block(x)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Decoder path
        for layer in self.decoder:
            x = layer(x)
        
        return x