"""
Training script for simple CNN magnitude-only denoising.
"""

import os
import logging
import argparse
import torch

from simple_cnn.config import SimpleCNNConfig
from simple_cnn.trainer import SimpleMagnitudeTrainer
from sfcw_model.config import setup_logging


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Simple CNN for Magnitude Denoising')
    parser.add_argument('--config', type=str, choices=['fast', 'quick_test', 'default'], 
                       default='quick_test', help='Training configuration')
    parser.add_argument('--model_type', type=str, choices=['simple', 'residual'], 
                       default='simple', help='Model architecture type')
    parser.add_argument('--data_path', type=str, 
                       default='/mnt/home/taha.hussain@ad.five-d.ai/Dataset/data/dataset',
                       help='Path to dataset')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=None, help='Learning rate')
    
    args = parser.parse_args()
    
    # Setup configuration
    if args.config == 'fast':
        config = SimpleCNNConfig.fast_training()
    elif args.config == 'quick_test':
        config = SimpleCNNConfig.quick_test()
    else:
        config = SimpleCNNConfig()
    
    # Override with command line arguments
    if args.data_path:
        config.data_path = args.data_path
    if args.device:
        config.device = args.device
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.num_epochs:
        config.num_epochs = args.num_epochs
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    
    # Setup logging
    log_file = os.path.join(config.output_dir, 'magnitude_training.log')
    setup_logging(level=getattr(logging, config.log_level), log_file=log_file)
    
    logger = logging.getLogger(__name__)
    logger.info("Starting Simple CNN Magnitude Denoising Training")
    logger.info(f"Configuration: {config}")
    logger.info(f"Model type: {args.model_type}")
    logger.info(f"Using device: {config.device}")
    
    # Check CUDA availability
    if config.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, switching to CPU")
        config.device = 'cpu'
    
    try:
        # Initialize trainer
        trainer = SimpleMagnitudeTrainer(config)
        
        # Setup data and model
        trainer.setup_data()
        trainer.setup_model(args.model_type)
        
        # Train
        training_results = trainer.train()
        
        # Evaluate
        test_results = trainer.evaluate()
        
        logger.info("Training completed successfully!")
        logger.info(f"Best validation loss: {trainer.best_val_loss:.6f}")
        logger.info(f"Test results: {test_results}")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()