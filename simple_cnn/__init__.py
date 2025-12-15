"""
Simple CNN for magnitude-only denoising of SFCW radar signals.
"""

from .model import SimpleMagnitudeCNN
from .dataset import MagnitudeDataset
from .trainer import SimpleMagnitudeTrainer
from .config import SimpleCNNConfig

__all__ = ['SimpleMagnitudeCNN', 'MagnitudeDataset', 'SimpleMagnitudeTrainer', 'SimpleCNNConfig']