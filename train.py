#!/usr/bin/env python3
"""
Main training script for SFCW radar frequency domain denoising.

Usage:
    # Default training
    python train.py --data-dir /path/to/dataset
    
    # Fast training (fewer models/epochs)
    python train.py --data-dir /path/to/dataset --config fast
    
    # High quality training
    python train.py --data-dir /path/to/dataset --config high_quality
    
    # Custom settings
    python train.py --data-dir /path/to/dataset --epochs 50 --batch-size 64 --evaluate
"""

import argparse
import logging
import sys
from pathlib import Path
import torch

# Add project directory to path
sys.path.insert(0, str(Path(__file__).parent))

from sfcw_model import TrainingConfig, SFCWDataset, SFCWTrainer, setup_logging


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='SFCW Radar Denoising Training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, required=False, default=None,
                        help='Path to dataset directory (default: /mnt/home/taha.hussain@ad.five-d.ai/Dataset/data/dataset)')
    
    # Model range
    parser.add_argument('--model-start', type=int, default=None,
                        help='Start of model range (default: from config preset)')
    parser.add_argument('--model-end', type=int, default=None,
                        help='End of model range (default: from config preset)')
    parser.add_argument('--configs', type=str, nargs='+', default=None,
                        help='Configurations to use (e.g., original aug1 aug2)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--dropout-rate', type=float, default=None,
                        help='Dropout rate for regularization')
    parser.add_argument('--early-stopping', type=int, default=None,
                        help='Early stopping patience')
    
    # Data loading
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--loading-workers', type=int, default=8,
                        help='Number of workers for parallel file loading')
    
    # Output arguments
    parser.add_argument('--output-dir', type=str, default='./output',
                        help='Output directory for models and logs')
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging level')
    
    
    # Resuming training
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume training from')
    
    # Configuration presets
    parser.add_argument('--config', type=str, default='default',
                        choices=['default', 'fast', 'high_quality', 'quick_test', 'full'],
                        help='Configuration preset')
    
    # Evaluation
    parser.add_argument('--evaluate', action='store_true',
                        help='Run evaluation after training')
    parser.add_argument('--eval-samples', type=int, default=5,
                        help='Number of samples to visualize during evaluation')
    
    return parser.parse_args()


def create_config_from_args(args) -> TrainingConfig:
    """Create training configuration from command line arguments."""
    
    # Start with preset configuration
    if args.config == 'fast':
        config = TrainingConfig.fast_training()
    elif args.config == 'high_quality':
        config = TrainingConfig.high_quality()
    elif args.config == 'quick_test':
        config = TrainingConfig.quick_test()
    elif args.config == 'full':
        config = TrainingConfig.full_dataset()
    else:
        config = TrainingConfig()
    
    # Override data path only if specified, otherwise keep config default
    if args.data_dir is not None:
        config.data_path = args.data_dir
    
    # Override model range if specified
    if args.model_start is not None and args.model_end is not None:
        config.model_range = (args.model_start, args.model_end)
    elif args.model_start is not None:
        config.model_range = (args.model_start, config.model_range[1])
    elif args.model_end is not None:
        config.model_range = (config.model_range[0], args.model_end)
    
    # Override configs if specified
    if args.configs is not None:
        config.configs = args.configs
    
    # Override training parameters if specified
    if args.epochs is not None:
        config.num_epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.dropout_rate is not None:
        config.dropout_rate = args.dropout_rate
    if args.early_stopping is not None:
        config.early_stopping_patience = args.early_stopping
    
    # Data loading settings
    config.num_workers = args.num_workers
    config.num_loading_workers = args.loading_workers
    
    # Output settings
    config.output_dir = args.output_dir

    return config


def main():
    """Main training function."""
    args = parse_arguments()
    
    # Create output directory first (for log file)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_level = getattr(logging, args.log_level.upper())
    log_file = Path(args.output_dir) / "training.log"
    setup_logging(level=log_level, log_file=str(log_file))
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("SFCW Radar Denoising Training")
    logger.info("=" * 80)
    
    # Create configuration
    config = create_config_from_args(args)
    
    # Log configuration
    logger.info("Configuration:")
    logger.info(f"  Data path: {config.data_path}")
    logger.info(f"  Model range: {config.model_range}")
    logger.info(f"  Configs: {config.configs}")
    logger.info(f"  Epochs: {config.num_epochs}")
    logger.info(f"  Batch size: {config.batch_size}")
    logger.info(f"  Learning rate: {config.learning_rate}")
    logger.info(f"  Dropout: {config.dropout_rate}")
    logger.info(f"  Output: {config.output_dir}")
    
    try:
        # Check CUDA
        if torch.cuda.is_available():
            logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            logger.warning("CUDA not available - training will be slow!")
        
        # Load datasets ONCE and split
        logger.info("\nLoading datasets...")
        
        train_dataset, val_dataset, test_dataset = SFCWDataset.load_and_split(
            data_path=config.data_path,
            model_range=config.model_range,
            configs=config.configs,
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            seed=config.seed,
            num_workers=config.num_loading_workers
        )
        
        logger.info(f"Train: {len(train_dataset):,} samples")
        logger.info(f"Val: {len(val_dataset):,} samples")
        logger.info(f"Test: {len(test_dataset):,} samples")
        
        # Create trainer
        trainer = SFCWTrainer(config)
        
        # Train
        logger.info("\nStarting training...")
        trainer.train(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            resume_from_checkpoint=args.resume
        )
        
        logger.info("Training completed!")
        
        # Evaluate if requested
        if args.evaluate:
            logger.info("\nRunning evaluation...")
            
            # Load the best model for testing (not the final training state)
            if trainer.best_model_path and trainer.best_model_path.exists():
                logger.info(f"Loading best model for evaluation: {trainer.best_model_path}")
                trainer.load_checkpoint(str(trainer.best_model_path))
            else:
                logger.warning("No best model checkpoint found! Using final training state.")
            
            metrics = trainer.evaluate_model(test_dataset, num_samples=args.eval_samples)
            
            logger.info("\nFinal Results:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.6f}")
                else:
                    logger.info(f"  {key}: {value}")
        
    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        logger.exception("Full traceback:")
        sys.exit(1)
    
    logger.info("\nScript completed successfully!")


if __name__ == '__main__':
    main()