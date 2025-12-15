"""
Evaluation script for simple CNN magnitude-only denoising.
"""

import os
import logging
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from simple_cnn.config import SimpleCNNConfig
from simple_cnn.model import SimpleMagnitudeCNN, SimpleMagnitudeCNNWithResidual
from simple_cnn.dataset import MagnitudeDataset
from sfcw_model.config import setup_logging
from torch.utils.data import DataLoader


def load_model(checkpoint_path: str, model_type: str = 'simple'):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint['config']
    
    if model_type == 'simple':
        model = SimpleMagnitudeCNN(
            input_channels=config.input_channels,
            hidden_channels=config.hidden_channels,
            kernel_sizes=config.kernel_sizes,
            dropout_rate=config.dropout_rate
        )
    elif model_type == 'residual':
        model = SimpleMagnitudeCNNWithResidual(
            input_channels=config.input_channels,
            hidden_channels=config.hidden_channels,
            kernel_sizes=config.kernel_sizes,
            dropout_rate=config.dropout_rate,
            num_residual_blocks=2
        )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    scale_factor = checkpoint.get('scale_factor', None)
    
    return model, config, scale_factor


def evaluate_model(model, test_loader, device, scale_factor=None):
    """Evaluate model on test set."""
    model.eval()
    model = model.to(device)
    
    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0
    
    all_noisy = []
    all_clean = []
    all_denoised = []
    
    with torch.no_grad():
        for noisy, clean in test_loader:
            noisy = noisy.to(device)
            clean = clean.to(device)
            
            output = model(noisy)
            
            # Compute metrics
            mse = torch.mean((output - clean) ** 2)
            mae = torch.mean(torch.abs(output - clean))
            
            batch_size = noisy.size(0)
            total_mse += mse.item() * batch_size
            total_mae += mae.item() * batch_size
            total_samples += batch_size
            
            # Store samples for visualization
            if len(all_noisy) < 10:  # Store only first few batches
                all_noisy.extend(noisy.cpu())
                all_clean.extend(clean.cpu())
                all_denoised.extend(output.cpu())
    
    avg_mse = total_mse / total_samples
    avg_mae = total_mae / total_samples
    avg_rmse = np.sqrt(avg_mse)
    
    results = {
        'mse': avg_mse,
        'mae': avg_mae,
        'rmse': avg_rmse,
        'samples': (all_noisy[:10], all_clean[:10], all_denoised[:10])
    }
    
    return results


def plot_comparison(noisy_samples, clean_samples, denoised_samples, scale_factor=None, save_path=None):
    """Plot comparison of noisy, clean, and denoised signals."""
    num_samples = min(5, len(noisy_samples))
    
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 3 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Get magnitude data
        noisy_mag = noisy_samples[i][0].numpy()
        clean_mag = clean_samples[i][0].numpy()
        denoised_mag = denoised_samples[i][0].numpy()
        
        # Denormalize if needed
        if scale_factor is not None:
            noisy_mag *= scale_factor
            clean_mag *= scale_factor
            denoised_mag *= scale_factor
        
        # Plot
        axes[i, 0].plot(noisy_mag, 'r-', alpha=0.7, label='Noisy')
        axes[i, 0].set_title(f'Sample {i+1}: Noisy')
        axes[i, 0].grid(True, alpha=0.3)
        axes[i, 0].set_ylabel('Magnitude')
        
        axes[i, 1].plot(clean_mag, 'g-', alpha=0.7, label='Clean')
        axes[i, 1].set_title(f'Sample {i+1}: Clean (Target)')
        axes[i, 1].grid(True, alpha=0.3)
        
        axes[i, 2].plot(denoised_mag, 'b-', alpha=0.7, label='Denoised')
        axes[i, 2].set_title(f'Sample {i+1}: Denoised')
        axes[i, 2].grid(True, alpha=0.3)
        
        # Add comparison in the last subplot
        if i == num_samples - 1:
            for j in range(3):
                axes[i, j].set_xlabel('Frequency Bin')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_overlay_comparison(noisy_samples, clean_samples, denoised_samples, scale_factor=None, save_path=None):
    """Plot overlay comparison of signals."""
    num_samples = min(3, len(noisy_samples))
    
    fig, axes = plt.subplots(1, num_samples, figsize=(5 * num_samples, 5))
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        # Get magnitude data
        noisy_mag = noisy_samples[i][0].numpy()
        clean_mag = clean_samples[i][0].numpy()
        denoised_mag = denoised_samples[i][0].numpy()
        
        # Denormalize if needed
        if scale_factor is not None:
            noisy_mag *= scale_factor
            clean_mag *= scale_factor
            denoised_mag *= scale_factor
        
        # Plot overlayed
        axes[i].plot(noisy_mag, 'r-', alpha=0.6, label='Noisy', linewidth=1)
        axes[i].plot(clean_mag, 'g-', alpha=0.8, label='Clean', linewidth=2)
        axes[i].plot(denoised_mag, 'b--', alpha=0.8, label='Denoised', linewidth=1.5)
        
        axes[i].set_title(f'Sample {i+1}: Magnitude Comparison')
        axes[i].set_xlabel('Frequency Bin')
        axes[i].set_ylabel('Magnitude')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Overlay plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate Simple CNN for Magnitude Denoising')
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Path to model checkpoint')
    parser.add_argument('--model_type', type=str, choices=['simple', 'residual'], 
                       default='simple', help='Model architecture type')
    parser.add_argument('--data_path', type=str,
                       default='/mnt/home/taha.hussain@ad.five-d.ai/Dataset/data/dataset',
                       help='Path to dataset')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    setup_logging(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Simple CNN Magnitude Denoising Evaluation")
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Model type: {args.model_type}")
    
    # Check device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    try:
        # Load model
        logger.info("Loading model...")
        model, config, scale_factor = load_model(args.checkpoint, args.model_type)
        
        # Setup test dataset
        logger.info("Loading test dataset...")
        test_dataset = MagnitudeDataset(
            data_path=args.data_path,
            model_range=config.model_range,
            configs=config.configs,
            split='test',
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            seed=config.seed,
            normalize=True,
            scale_factor=scale_factor
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        logger.info(f"Test dataset size: {len(test_dataset)}")
        
        # Evaluate
        logger.info("Evaluating model...")
        results = evaluate_model(model, test_loader, device, scale_factor)
        
        # Print results
        logger.info("Evaluation Results:")
        logger.info(f"  MSE: {results['mse']:.6f}")
        logger.info(f"  MAE: {results['mae']:.6f}")
        logger.info(f"  RMSE: {results['rmse']:.6f}")
        
        # Generate plots
        logger.info("Generating plots...")
        noisy_samples, clean_samples, denoised_samples = results['samples']
        
        # Individual comparison plot
        comparison_path = output_dir / 'magnitude_comparison.png'
        plot_comparison(noisy_samples, clean_samples, denoised_samples, scale_factor, comparison_path)
        
        # Overlay comparison plot
        overlay_path = output_dir / 'magnitude_overlay.png'
        plot_overlay_comparison(noisy_samples, clean_samples, denoised_samples, scale_factor, overlay_path)
        
        # Save results to file
        results_file = output_dir / 'evaluation_results.txt'
        with open(results_file, 'w') as f:
            f.write(f"Simple CNN Magnitude Denoising Evaluation Results\\n")
            f.write(f"=" * 50 + "\\n")
            f.write(f"Model checkpoint: {args.checkpoint}\\n")
            f.write(f"Model type: {args.model_type}\\n")
            f.write(f"Test dataset size: {len(test_dataset)}\\n")
            f.write(f"Scale factor: {scale_factor}\\n")
            f.write(f"\\nMetrics:\\n")
            f.write(f"  MSE: {results['mse']:.6f}\\n")
            f.write(f"  MAE: {results['mae']:.6f}\\n")
            f.write(f"  RMSE: {results['rmse']:.6f}\\n")
        
        logger.info(f"Results saved to {results_file}")
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()