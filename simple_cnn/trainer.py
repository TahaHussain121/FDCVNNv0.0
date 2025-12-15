"""
Trainer for simple CNN magnitude-only denoising.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import logging
import os
import json
import csv
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from .model import SimpleMagnitudeCNN, SimpleMagnitudeCNNWithResidual
from .dataset import MagnitudeDataset
from .config import SimpleCNNConfig

logger = logging.getLogger(__name__)


class SimpleMagnitudeTrainer:
    """
    Trainer class for simple magnitude-only CNN denoising.
    """
    
    def __init__(self, config: SimpleCNNConfig):
        """
        Initialize the trainer.
        
        Args:
            config: Training configuration
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Set random seeds
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(config.seed)
        
        # Initialize components
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stopping_counter = 0
        
        # Metrics storage
        self.train_losses = []
        self.val_losses = []
        self.train_metrics = []
        self.val_metrics = []
        
        # Setup directories
        self._setup_directories()
    
    def _setup_directories(self) -> None:
        """Setup necessary directories."""
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.model_save_dir).mkdir(parents=True, exist_ok=True)
        if self.config.save_plots:
            Path(self.config.plot_dir).mkdir(parents=True, exist_ok=True)
    
    def setup_data(self) -> None:
        """Setup data loaders."""
        logger.info("Setting up data loaders...")
        
        # Create datasets
        train_dataset = MagnitudeDataset(
            data_path=self.config.data_path,
            model_range=self.config.model_range,
            configs=self.config.configs,
            split='train',
            train_ratio=self.config.train_ratio,
            val_ratio=self.config.val_ratio,
            seed=self.config.seed,
            num_workers=self.config.num_loading_workers,
            normalize=True
        )
        
        # Get scale factor from training data for consistent normalization
        scale_factor = train_dataset.get_scale_factor()
        
        val_dataset = MagnitudeDataset(
            data_path=self.config.data_path,
            model_range=self.config.model_range,
            configs=self.config.configs,
            split='val',
            train_ratio=self.config.train_ratio,
            val_ratio=self.config.val_ratio,
            seed=self.config.seed,
            num_workers=self.config.num_loading_workers,
            normalize=True,
            scale_factor=scale_factor
        )
        
        test_dataset = MagnitudeDataset(
            data_path=self.config.data_path,
            model_range=self.config.model_range,
            configs=self.config.configs,
            split='test',
            train_ratio=self.config.train_ratio,
            val_ratio=self.config.val_ratio,
            seed=self.config.seed,
            num_workers=self.config.num_loading_workers,
            normalize=True,
            scale_factor=scale_factor
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True
        )
        
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True
        )
        
        # Store scale factor for later use
        self.scale_factor = scale_factor
        
        logger.info(f"Data loaded: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
        logger.info(f"Scale factor: {scale_factor}")
    
    def setup_model(self, model_type: str = 'simple') -> None:
        """
        Setup model, optimizer, and scheduler.
        
        Args:
            model_type: Type of model ('simple' or 'residual')
        """
        logger.info(f"Setting up {model_type} model...")
        
        # Create model
        if model_type == 'simple':
            self.model = SimpleMagnitudeCNN(
                input_channels=self.config.input_channels,
                hidden_channels=self.config.hidden_channels,
                kernel_sizes=self.config.kernel_sizes,
                dropout_rate=self.config.dropout_rate
            )
        elif model_type == 'residual':
            self.model = SimpleMagnitudeCNNWithResidual(
                input_channels=self.config.input_channels,
                hidden_channels=self.config.hidden_channels,
                kernel_sizes=self.config.kernel_sizes,
                dropout_rate=self.config.dropout_rate,
                num_residual_blocks=2
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Move to device
        self.model = self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        
        # Setup scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Log model info
        model_info = self.model.get_model_size()
        logger.info(f"Model info: {model_info}")
    
    def train_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_mse = 0.0
        total_samples = 0
        
        for batch_idx, (noisy, clean) in enumerate(self.train_loader):
            noisy = noisy.to(self.device)  # (B, 1, 128)
            clean = clean.to(self.device)  # (B, 1, 128)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(noisy)  # (B, 1, 128)
            
            # Compute loss (MSE for magnitude)
            loss = nn.MSELoss()(output, clean)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Accumulate metrics
            batch_size = noisy.size(0)
            total_loss += loss.item() * batch_size
            total_mse += loss.item() * batch_size
            total_samples += batch_size
            
            if batch_idx % 100 == 0:
                logger.debug(f"Train batch {batch_idx}: loss={loss.item():.6f}")
        
        # Calculate averages
        avg_loss = total_loss / total_samples
        avg_mse = total_mse / total_samples
        
        metrics = {
            'mse': avg_mse,
            'rmse': np.sqrt(avg_mse)
        }
        
        return avg_loss, metrics
    
    def validate_epoch(self) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch."""
        self.model.eval()
        
        total_loss = 0.0
        total_mse = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for noisy, clean in self.val_loader:
                noisy = noisy.to(self.device)
                clean = clean.to(self.device)
                
                # Forward pass
                output = self.model(noisy)
                
                # Compute loss
                loss = nn.MSELoss()(output, clean)
                
                # Accumulate metrics
                batch_size = noisy.size(0)
                total_loss += loss.item() * batch_size
                total_mse += loss.item() * batch_size
                total_samples += batch_size
        
        # Calculate averages
        avg_loss = total_loss / total_samples
        avg_mse = total_mse / total_samples
        
        metrics = {
            'mse': avg_mse,
            'rmse': np.sqrt(avg_mse)
        }
        
        return avg_loss, metrics
    
    def train(self) -> Dict[str, List[float]]:
        """Full training loop."""
        logger.info("Starting training...")
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_loss, train_metrics = self.train_epoch()
            
            # Validate epoch
            val_loss, val_metrics = self.validate_epoch()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_metrics.append(train_metrics)
            self.val_metrics.append(val_metrics)
            
            # Log progress
            logger.info(
                f"Epoch {epoch+1}/{self.config.num_epochs}: "
                f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, "
                f"Train RMSE: {train_metrics['rmse']:.6f}, Val RMSE: {val_metrics['rmse']:.6f}"
            )
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.early_stopping_counter = 0
                self.save_model('best_model.pth')
                logger.info(f"New best model saved with val loss: {val_loss:.6f}")
            else:
                self.early_stopping_counter += 1
            
            # Early stopping
            if self.early_stopping_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
                break
            
            # Save checkpoint
            if (epoch + 1) % self.config.checkpoint_interval == 0:
                self.save_model(f'checkpoint_epoch_{epoch+1}.pth')
            
            # Plot results
            if self.config.plot_results and (epoch + 1) % self.config.plot_interval == 0:
                self.plot_training_progress()
        
        # Save final metrics
        self.save_training_log()
        
        # Final plots
        if self.config.plot_results:
            self.plot_training_progress()
            self.plot_sample_results()
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_metrics': self.train_metrics,
            'val_metrics': self.val_metrics
        }
    
    def save_model(self, filename: str) -> None:
        """Save model checkpoint."""
        filepath = os.path.join(self.config.model_save_dir, filename)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'epoch': self.current_epoch,
            'best_val_loss': self.best_val_loss,
            'config': self.config,
            'scale_factor': self.scale_factor
        }
        
        torch.save(checkpoint, filepath)
        logger.debug(f"Model saved to {filepath}")
    
    def save_training_log(self) -> None:
        """Save training metrics to CSV."""
        log_file = os.path.join(self.config.output_dir, 'magnitude_training_log.csv')
        
        with open(log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'val_loss', 'train_rmse', 'val_rmse'])
            
            for i in range(len(self.train_losses)):
                writer.writerow([
                    i + 1,
                    self.train_losses[i],
                    self.val_losses[i],
                    self.train_metrics[i]['rmse'],
                    self.val_metrics[i]['rmse']
                ])
        
        logger.info(f"Training log saved to {log_file}")
    
    def plot_training_progress(self) -> None:
        """Plot training progress."""
        if not self.config.save_plots:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Loss plot
        epochs = range(1, len(self.train_losses) + 1)
        ax1.plot(epochs, self.train_losses, label='Train Loss')
        ax1.plot(epochs, self.val_losses, label='Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('MSE Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True)
        
        # RMSE plot
        train_rmse = [m['rmse'] for m in self.train_metrics]
        val_rmse = [m['rmse'] for m in self.val_metrics]
        ax2.plot(epochs, train_rmse, label='Train RMSE')
        ax2.plot(epochs, val_rmse, label='Validation RMSE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('RMSE')
        ax2.set_title('Training and Validation RMSE')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(self.config.plot_dir, 'magnitude_training_progress.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.debug(f"Training progress plot saved to {plot_path}")
    
    def plot_sample_results(self, num_samples: int = 5) -> None:
        """Plot sample denoising results."""
        if not self.config.save_plots:
            return
        
        self.model.eval()
        
        # Get a few test samples
        test_iter = iter(self.test_loader)
        noisy, clean = next(test_iter)
        
        with torch.no_grad():
            noisy_gpu = noisy[:num_samples].to(self.device)
            denoised = self.model(noisy_gpu).cpu()
        
        # Plot results
        fig, axes = plt.subplots(num_samples, 3, figsize=(15, 3 * num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_samples):
            # Denormalize for visualization if needed
            noisy_mag = noisy[i, 0, :].numpy()
            clean_mag = clean[i, 0, :].numpy()
            denoised_mag = denoised[i, 0, :].numpy()
            
            if self.scale_factor is not None:
                noisy_mag *= self.scale_factor
                clean_mag *= self.scale_factor
                denoised_mag *= self.scale_factor
            
            # Plot
            axes[i, 0].plot(noisy_mag)
            axes[i, 0].set_title(f'Sample {i+1}: Noisy Magnitude')
            axes[i, 0].grid(True)
            
            axes[i, 1].plot(clean_mag)
            axes[i, 1].set_title(f'Sample {i+1}: Clean Magnitude')
            axes[i, 1].grid(True)
            
            axes[i, 2].plot(denoised_mag)
            axes[i, 2].set_title(f'Sample {i+1}: Denoised Magnitude')
            axes[i, 2].grid(True)
        
        plt.tight_layout()
        plot_path = os.path.join(self.config.plot_dir, 'magnitude_sample_results.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.debug(f"Sample results plot saved to {plot_path}")
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on test set."""
        logger.info("Evaluating on test set...")
        
        self.model.eval()
        
        total_mse = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for noisy, clean in self.test_loader:
                noisy = noisy.to(self.device)
                clean = clean.to(self.device)
                
                output = self.model(noisy)
                
                mse = nn.MSELoss()(output, clean)
                
                batch_size = noisy.size(0)
                total_mse += mse.item() * batch_size
                total_samples += batch_size
        
        avg_mse = total_mse / total_samples
        
        results = {
            'test_mse': avg_mse,
            'test_rmse': np.sqrt(avg_mse)
        }
        
        logger.info(f"Test Results: MSE={avg_mse:.6f}, RMSE={np.sqrt(avg_mse):.6f}")
        
        return results