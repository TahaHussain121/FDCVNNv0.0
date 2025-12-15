#!/usr/bin/env python3
"""
Evaluation script for saved SFCW radar denoising models.

Usage:
    # Evaluate best model
    python evaluate.py --model ./output/checkpoints/best_model.pt --data-dir /path/to/dataset
    
    # Evaluate with custom settings
    python evaluate.py --model ./output/checkpoints/best_model.pt --data-dir /path/to/dataset --batch-size 32 --num-samples 10
    
    # Evaluate without normalization (for old models)
    python evaluate.py --model ./output/checkpoints/best_model.pt --data-dir /path/to/dataset --no-normalize
"""

import argparse
import logging
import sys
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import DataLoader

# Add project directory to path
sys.path.insert(0, str(Path(__file__).parent))

from sfcw_model import TrainingConfig, SFCWDataset, SFCWTrainer, setup_logging
from sfcw_model.utils import (
    complex_mse_loss, 
    complex_mse_loss_absolute,
    complex_mag_phase_loss,
    plot_denoising_results, 
    compute_snr
)


def parse_arguments():
    """Parse command line arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description='SFCW Radar Denoising Model Evaluation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument('--model', type=str, default='./Saved_Models/best_model.pt',
                        help='Path to saved model checkpoint (default: ./Saved_Models/best_model.pt)')
    parser.add_argument('--data-dir', type=str, required=False, default=None,
                        help='Path to dataset directory (default: from checkpoint config)')
    
    # Model configuration
    parser.add_argument('--model-start', type=int, default=None,
                        help='Start of model range (default: from checkpoint config)')
    parser.add_argument('--model-end', type=int, default=None,
                        help='End of model range (default: from checkpoint config)')
    parser.add_argument('--configs', type=str, nargs='+', default=None,
                        help='Configurations to use (e.g., original aug1 aug2)')
    
    # Evaluation settings
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--num-samples', type=int, default=5,
                        help='Number of samples to visualize')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loader workers')
    
    # Data loading
    parser.add_argument('--loading-workers', type=int, default=8,
                        help='Number of workers for parallel file loading')
    
    # Normalization
    parser.add_argument('--no-normalize', action='store_true',
                        help='Disable data normalization (for models trained without it)')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='./eval_output',
                        help='Output directory for evaluation results')
    parser.add_argument('--log-level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        help='Logging level')
    
    # Dataset split to evaluate
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Which data split to evaluate on')
    
    return parser.parse_args()


def load_model_checkpoint(checkpoint_path: str, device: torch.device) -> tuple:
    """
    Load model checkpoint and extract configuration.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load checkpoint to
    
    Returns:
        tuple: (checkpoint_dict, config_dict)
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract configuration from checkpoint
    if 'config' in checkpoint:
        config_dict = checkpoint['config']
    else:
        raise ValueError("No configuration found in checkpoint")
    
    return checkpoint, config_dict


def create_config_from_checkpoint(args, checkpoint_config: dict) -> TrainingConfig:
    """Create configuration from checkpoint and command line args."""
    
    # Start with default configuration
    config = TrainingConfig()
    
    # Update with checkpoint config
    for key, value in checkpoint_config.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    # Override with command line arguments only if specified
    if args.data_dir is not None:
        config.data_path = args.data_dir
    
    config.batch_size = args.batch_size
    config.num_workers = args.num_workers
    config.num_loading_workers = args.loading_workers
    config.output_dir = args.output_dir
    config.model_save_dir = str(Path(args.output_dir) / "checkpoints")
    config.plot_dir = str(Path(args.output_dir) / "plots")
    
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

    return config


def evaluate_model_with_denormalization(
    model: torch.nn.Module,
    dataset: SFCWDataset,
    device: torch.device,
    output_dir: Path,
    num_samples: int = 5,
    num_workers: int = 4,
    logger: logging.Logger = None
) -> dict:
    """
    Evaluate model with proper denormalization.

    Args:
        model: The trained model
        dataset: Dataset (with scale_factor for denormalization)
        device: Torch device
        output_dir: Directory for saving plots
        num_samples: Number of samples to visualize
        num_workers: Number of data loader workers
        logger: Logger instance

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    # Create output directory for plots
    output_dir.mkdir(parents=True, exist_ok=True)

    test_loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=num_workers)
    
    total_loss_normalized = 0.0
    total_loss_original = 0.0
    snr_improvements = []
    
    # For metrics in original scale
    snr_noisy_list = []
    snr_denoised_list = []
    
    scale_factor = dataset.scale_factor
    normalize = dataset.normalize
    
    # Use the same loss function as training
    loss_fn = complex_mag_phase_loss
    
    if logger:
        logger.info(f"Evaluating on {len(test_loader)} samples...")
        logger.info(f"Normalization: {normalize}, Scale factor: {scale_factor:.6e}")
        logger.info(f"Loss function: complex_mag_phase_loss")
    
    with torch.no_grad():
        for batch_idx, (noisy_data, clean_data) in enumerate(test_loader):
            noisy_data = noisy_data.to(device)
            clean_data = clean_data.to(device)
            
            # Forward pass (normalized space)
            denoised_data = model(noisy_data)
            
            # Loss in normalized space (same as training)
            loss_normalized = loss_fn(denoised_data, clean_data)
            total_loss_normalized += loss_normalized.item()
            
            # Convert to numpy for metrics
            noisy_np = noisy_data.cpu().numpy()[0]
            clean_np = clean_data.cpu().numpy()[0]
            denoised_np = denoised_data.cpu().numpy()[0]
            
            # Denormalize for original scale metrics
            if normalize:
                noisy_original = noisy_np * scale_factor
                clean_original = clean_np * scale_factor
                denoised_original = denoised_np * scale_factor
                
                # Loss in original scale
                loss_original = np.mean((denoised_original - clean_original) ** 2)
                total_loss_original += loss_original
            else:
                noisy_original = noisy_np
                clean_original = clean_np
                denoised_original = denoised_np
                total_loss_original += loss_normalized.item()
            
            # Compute SNR in original scale
            snr_noisy = compute_snr(clean_original, noisy_original)
            snr_denoised = compute_snr(clean_original, denoised_original)
            snr_improvement = snr_denoised - snr_noisy
            
            snr_noisy_list.append(snr_noisy)
            snr_denoised_list.append(snr_denoised)
            snr_improvements.append(snr_improvement)
            
            # Visualize first few samples (in original scale)
            if batch_idx < num_samples:
                plot_path = output_dir / f"test_sample_{batch_idx + 1}.png"
                
                # Debug: Check magnitude ranges
                noisy_mag_range = f"{np.abs(noisy_original).min():.2e} - {np.abs(noisy_original).max():.2e}"
                clean_mag_range = f"{np.abs(clean_original).min():.2e} - {np.abs(clean_original).max():.2e}"
                denoised_mag_range = f"{np.abs(denoised_original).min():.2e} - {np.abs(denoised_original).max():.2e}"
                
                title = (
                    f"Test Sample {batch_idx + 1} | Scale: {scale_factor:.2e} | Norm: {normalize}\n"
                    f"SNR improvement: {snr_improvement:.2f} dB "
                    f"(Noisy: {snr_noisy:.2f} dB → Denoised: {snr_denoised:.2f} dB)\n"
                    f"Mag ranges - Noisy: {noisy_mag_range}, Clean: {clean_mag_range}, Denoised: {denoised_mag_range}"
                )
                plot_denoising_results(
                    noisy_original, clean_original, denoised_original,
                    title=title, save_path=str(plot_path)
                )
                
                if logger:
                    logger.info(f"  Sample {batch_idx + 1}: SNR {snr_noisy:.2f} → {snr_denoised:.2f} dB (Δ {snr_improvement:+.2f} dB)")
    
    # Compute metrics
    num_samples_total = len(test_loader)
    
    metrics = {
        # Losses
        'test_loss_normalized': total_loss_normalized / num_samples_total,
        'test_loss_original_scale': total_loss_original / num_samples_total,
        
        # SNR metrics (the important ones!)
        'avg_snr_improvement_db': np.mean(snr_improvements),
        'std_snr_improvement_db': np.std(snr_improvements),
        'min_snr_improvement_db': np.min(snr_improvements),
        'max_snr_improvement_db': np.max(snr_improvements),
        
        # Absolute SNR values
        'avg_snr_noisy_db': np.mean(snr_noisy_list),
        'avg_snr_denoised_db': np.mean(snr_denoised_list),
        
        # Dataset info
        'num_test_samples': num_samples_total,
        'scale_factor': scale_factor,
        'normalized': normalize
    }
    
    return metrics


def main():
    """Main evaluation function."""
    args = parse_arguments()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_level = getattr(logging, args.log_level.upper())
    log_file = output_dir / "evaluation.log"
    setup_logging(level=log_level, log_file=str(log_file))
    
    logger = logging.getLogger(__name__)
    logger.info("=" * 80)
    logger.info("SFCW Radar Denoising Model Evaluation")
    logger.info("=" * 80)
    
    try:
        # Check CUDA first
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            logger.info(f"CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("CUDA not available - evaluation will use CPU")
        
        # Load checkpoint
        checkpoint, checkpoint_config = load_model_checkpoint(args.model, device)
        logger.info(f"Loaded checkpoint from epoch: {checkpoint.get('epoch', 'Unknown')}")
        logger.info(f"Best validation loss: {checkpoint.get('best_val_loss', 'Unknown')}")
        
        # Create configuration
        config = create_config_from_checkpoint(args, checkpoint_config)
        
        # Determine normalization setting
        normalize = not args.no_normalize
        
        # Log configuration
        logger.info("\nEvaluation Configuration:")
        logger.info(f"  Model: {args.model}")
        logger.info(f"  Data path: {config.data_path}")
        logger.info(f"  Model range: {config.model_range}")
        logger.info(f"  Configs: {config.configs}")
        logger.info(f"  Split to evaluate: {args.split}")
        logger.info(f"  Batch size: {config.batch_size}")
        logger.info(f"  Normalization: {normalize}")
        logger.info(f"  Output: {args.output_dir}")
        
        # Load datasets with normalization
        logger.info(f"\nLoading datasets...")
        train_dataset, val_dataset, test_dataset = SFCWDataset.load_and_split(
            data_path=config.data_path,
            model_range=config.model_range,
            configs=config.configs,
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            seed=config.seed,
            num_workers=config.num_loading_workers,
            normalize=normalize
        )
        
        # Select the dataset split to evaluate
        if args.split == 'train':
            eval_dataset = train_dataset
        elif args.split == 'val':
            eval_dataset = val_dataset
        else:
            eval_dataset = test_dataset
        
        logger.info(f"\nEvaluating on {args.split} set: {len(eval_dataset):,} samples")
        logger.info(f"Scale factor: {eval_dataset.scale_factor:.6e}")
        
        # Create trainer (this initializes the model)
        trainer = SFCWTrainer(config)
        
        # Load model weights from checkpoint
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.model.to(device)
        logger.info("Model weights loaded successfully")
        
        logger.info("\nStarting evaluation...")
        
        # Run evaluation with denormalization
        metrics = evaluate_model_with_denormalization(
            model=trainer.model,
            dataset=eval_dataset,
            device=device,
            output_dir=output_dir / "plots",
            num_samples=args.num_samples,
            num_workers=config.num_workers,
            logger=logger
        )
        
        # Print results
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 80)
        
        # Key metrics first
        logger.info("\n📊 KEY METRICS (Report these in your thesis):")
        logger.info(f"  SNR Improvement: {metrics['avg_snr_improvement_db']:.2f} ± {metrics['std_snr_improvement_db']:.2f} dB")
        logger.info(f"  SNR Range: [{metrics['min_snr_improvement_db']:.2f}, {metrics['max_snr_improvement_db']:.2f}] dB")
        logger.info(f"  Avg Noisy SNR: {metrics['avg_snr_noisy_db']:.2f} dB")
        logger.info(f"  Avg Denoised SNR: {metrics['avg_snr_denoised_db']:.2f} dB")
        
        logger.info("\n📉 LOSS VALUES:")
        logger.info(f"  Test Loss (mag+phase): {metrics['test_loss_normalized']:.6f}")
        logger.info(f"  Test Loss (original scale MSE): {metrics['test_loss_original_scale']:.6e}")
        
        logger.info("\n📁 DATASET INFO:")
        logger.info(f"  Test samples: {metrics['num_test_samples']}")
        logger.info(f"  Scale factor: {metrics['scale_factor']:.6e}")
        logger.info(f"  Normalized: {metrics['normalized']}")
        
        logger.info("\n" + "=" * 80)
        logger.info(f"Evaluation plots saved to: {output_dir / 'plots'}")
        logger.info("Evaluation completed successfully!")
        
    except KeyboardInterrupt:
        logger.warning("\nEvaluation interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        logger.exception("Full traceback:")
        sys.exit(1)


if __name__ == '__main__':
    main()