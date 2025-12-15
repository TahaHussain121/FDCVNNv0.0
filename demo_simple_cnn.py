"""
Demo script to test the simple CNN magnitude denoising with a small dataset.
"""

import os
import logging
import torch

from simple_cnn.config import SimpleCNNConfig
from simple_cnn.trainer import SimpleMagnitudeTrainer
from sfcw_model.config import setup_logging


def main():
    """Quick demo of the simple CNN magnitude denoising."""
    
    # Setup logging
    setup_logging(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Simple CNN Magnitude Denoising Demo")
    
    # Use quick test configuration
    config = SimpleCNNConfig.quick_test()
    
    # Update paths for demo
    config.output_dir = './demo_output'
    config.model_save_dir = './demo_model'
    config.plot_dir = './demo_plots'
    
    logger.info(f"Demo configuration: {config}")
    logger.info(f"Using device: {config.device}")
    
    # Check CUDA availability
    if config.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, switching to CPU")
        config.device = 'cpu'
    
    try:
        # Initialize trainer
        logger.info("Initializing trainer...")
        trainer = SimpleMagnitudeTrainer(config)
        
        # Setup data
        logger.info("Setting up data...")
        trainer.setup_data()
        
        # Test both model types
        for model_type in ['simple', 'residual']:
            logger.info(f"\\n{'='*50}")
            logger.info(f"Testing {model_type} model")
            logger.info(f"{'='*50}")
            
            # Setup model
            trainer.setup_model(model_type)
            
            # Reset training state
            trainer.current_epoch = 0
            trainer.best_val_loss = float('inf')
            trainer.early_stopping_counter = 0
            trainer.train_losses = []
            trainer.val_losses = []
            trainer.train_metrics = []
            trainer.val_metrics = []
            
            # Train
            training_results = trainer.train()
            
            # Evaluate
            test_results = trainer.evaluate()
            
            logger.info(f"{model_type.capitalize()} model results:")
            logger.info(f"  Best validation loss: {trainer.best_val_loss:.6f}")
            logger.info(f"  Test results: {test_results}")
            
            # Save model with descriptive name
            trainer.save_model(f'demo_{model_type}_model.pth')
        
        logger.info("\\nDemo completed successfully!")
        logger.info("Check the demo_output, demo_model, and demo_plots directories for results.")
        
    except KeyboardInterrupt:
        logger.info("Demo interrupted by user")
    except Exception as e:
        logger.error(f"Demo failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()