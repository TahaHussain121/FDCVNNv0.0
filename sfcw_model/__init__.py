"""
SFCW Radar Denoising Model Package

A neural network-based denoising solution for SFCW (Stepped Frequency Continuous Wave)
radar signals in the frequency domain.

Modules:
    config: Training configuration management
    dataset: Data loading with parallel I/O and pre-converted tensors
    model: Complex-valued neural network architecture
    trainer: Training loop and evaluation
    utils: Helper functions for complex operations, loss, and visualization
"""

from .config import TrainingConfig, setup_logging
from .dataset import SFCWDataset
from .model import Net
from .trainer import SFCWTrainer
from .utils import (
    Log_Magnitude,
    ComplexDropout,
    complex_mse_loss,
    compute_snr,
    plot_denoising_results,
    plot_training_curves
)

__all__ = [
    # Config
    'TrainingConfig',
    'setup_logging',
    # Dataset
    'SFCWDataset',
    # Model
    'Net',
    # Trainer
    'SFCWTrainer',
    # Utils
    'Log_Magnitude',
    'ComplexDropout',
    'complex_mse_loss',
    'compute_snr',
    'plot_denoising_results',
    'plot_training_curves'
]

__version__ = '1.0.0'