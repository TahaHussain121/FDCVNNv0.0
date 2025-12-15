"""
Configuration settings for simple CNN magnitude denoising model.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional, List, Tuple


@dataclass
class SimpleCNNConfig:
    """Configuration class for simple CNN magnitude-only denoising."""
    
    # Data parameters
    data_path: str = '/mnt/home/taha.hussain@ad.five-d.ai/Dataset/data/dataset'
    model_range: Tuple[int, int] = (1, 10)
    configs: Optional[List[str]] = None
    
    # Training parameters
    batch_size: int = 32
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    early_stopping_patience: int = 10
    
    # Data split ratios
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    # test_ratio is computed as: 1.0 - train_ratio - val_ratio
    
    # Model parameters
    dropout_rate: float = 0.2
    input_channels: int = 1  # Only magnitude
    hidden_channels: List[int] = (32, 64, 32, 16)
    kernel_sizes: List[int] = (3, 3, 3, 3)
    
    # Training settings
    num_workers: int = 4
    device: str = 'cuda'
    seed: int = 42

    # Data loading optimization
    num_loading_workers: int = 8  # Workers for parallel file loading
    
    # Logging and output
    log_level: str = 'INFO'
    log_file: Optional[str] = None
    output_dir: str = './output'
    model_save_dir: str = './simple_cnn_saved_model'
    checkpoint_interval: int = 5
    
    # Visualization
    plot_results: bool = True
    save_plots: bool = True
    plot_dir: str = './plots'
    plot_interval: int = 10
    
    def __post_init__(self):
        """Post-initialization setup."""
        if self.configs is None:
            self.configs = ['original', 'aug1', 'aug2', 'aug3', 'aug4']

        # Ensure directories exist
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.model_save_dir, exist_ok=True)
        if self.save_plots:
            os.makedirs(self.plot_dir, exist_ok=True)
    
    @classmethod
    def fast_training(cls):
        """Configuration for fast training (reduced epochs and models)."""
        return cls(
            model_range=(1, 20),
            configs=['original', 'aug1', 'aug2', 'aug3', 'aug4'],
            num_epochs=50,
            batch_size=32,
            early_stopping_patience=5,
            learning_rate=1e-3
        )
    
    @classmethod
    def quick_test(cls):
        """Configuration for quick testing."""
        return cls(
            model_range=(1, 5),
            configs=['original', 'aug1'],
            num_epochs=10,
            batch_size=16,
            hidden_channels=[16, 32, 16],
            learning_rate=1e-3
        )