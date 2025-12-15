"""
Configuration settings for SFCW radar denoising model training.
"""

import logging
import os
from dataclasses import dataclass
from typing import Optional, List, Tuple


def setup_logging(level: int = logging.INFO, log_file: Optional[str] = None) -> None:
    """
    Setup logging configuration.
    
    Args:
        level: Logging level (e.g., logging.INFO, logging.DEBUG)
        log_file: Optional log file path. If provided, logs will be written to file
    """
    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


@dataclass
class TrainingConfig:
    """Configuration class for SFCW training parameters."""
    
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
    model_save_dir: str = './Saved_Model'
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

        # Directories are created by the trainer when needed
        # Just ensure the output dir exists for logs
        os.makedirs(self.output_dir, exist_ok=True)
    
    @classmethod
    def fast_training(cls):
        """Configuration for fast training (reduced epochs and models)."""
        return cls(
            model_range=(1, 20),
            configs=['original', 'aug1', 'aug2', 'aug3', 'aug4'],
            num_epochs=50,
            batch_size=2,
            early_stopping_patience=5,
            learning_rate=1e-4
        )
    
    @classmethod
    def high_quality(cls):
        """Configuration for high quality training."""
        return cls(
            model_range=(1, 100),
            configs=None,  # All configurations
            num_epochs=200,
            batch_size=64,
            early_stopping_patience=20,
            learning_rate=5e-5
        )
    
    @classmethod
    def full_dataset(cls):
        """Configuration for full dataset training."""
        return cls(
            model_range=(1, 1400),
            configs=None,
            num_epochs=200,
            batch_size=64
        )
    
    @classmethod
    def quick_test(cls):
        """Configuration for quick testing."""
        return cls(
            model_range=(1, 9),
            configs=['original', 'aug1', 'aug2', 'aug3', 'aug4'],
            num_epochs=5,
            batch_size=16
        )