"""
Training management for SFCW radar denoising model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import logging
import time
import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import TrainingConfig
from .model import Net
from .dataset import SFCWDataset
from .utils import complex_mse_loss, complex_mse_loss_absolute, complex_mag_phase_loss, plot_denoising_results, plot_training_curves, compute_snr

logger = logging.getLogger(__name__)


class SFCWTrainer:
    """
    Trainer class for SFCW radar denoising model.
    
    Handles:
    - Model initialization and setup
    - Training and validation loops
    - Learning rate scheduling
    - Checkpointing
    - Visualization
    """
    
    def __init__(self, config: TrainingConfig):
        """
        Initialize the SFCW trainer.
        
        Args:
            config: Training configuration object
        """
        self.config = config
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info(f"GPU: {gpu_name}, Memory: {gpu_memory:.1f} GB")
        
        # Initialize model
        self.model = Net(dropout_rate=config.dropout_rate).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        logger.info(f"Optimizer: Adam (lr={config.learning_rate}, wd={config.weight_decay})")
        
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
        )
        
        # Loss function (explicit magnitude + phase preservation)
        self.loss_fn = complex_mag_phase_loss
        
        # Training tracking
        self.current_epoch = 0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.learning_rates: List[float] = []
        self.best_val_loss = float('inf')
        self.best_model_path = None
        
        # Output directories
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Use model_save_dir from config for checkpoints
        self.checkpoint_dir = Path(config.model_save_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Use plot_dir from config for plots
        self.plot_dir = Path(config.plot_dir)
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup CSV logging
        self.csv_file = self.output_dir / "training_log.csv"
        self.iteration_csv_file = self.output_dir / "iteration_log.csv"
        self._init_csv_files()
        
        logger.info(f"Output: {self.output_dir}")
        logger.info(f"Training CSV: {self.csv_file}")
        logger.info(f"Iteration CSV: {self.iteration_csv_file}")
    
    def setup_data_loaders(self, train_dataset: SFCWDataset, val_dataset: SFCWDataset) -> None:
        """Setup data loaders for training and validation."""
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True if self.device.type == 'cuda' else False,
            persistent_workers=True if self.config.num_workers > 0 else False,
            prefetch_factor=2 if self.config.num_workers > 0 else None
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=True if self.device.type == 'cuda' else False,
            persistent_workers=True if self.config.num_workers > 0 else False,
            prefetch_factor=2 if self.config.num_workers > 0 else None
        )
        
        logger.info(f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}")
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        start_time = time.time()
        
        # Log every N iterations (more frequent for smaller datasets)
        log_interval = max(1, min(100, num_batches // 20))
        
        for batch_idx, (noisy_data, clean_data) in enumerate(self.train_loader):
            iter_start_time = time.time()
            
            noisy_data = noisy_data.to(self.device, non_blocking=True)
            clean_data = clean_data.to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad()
            outputs = self.model(noisy_data)
            
            # === ADD THIS DIAGNOSTIC BLOCK ===
            if batch_idx == 0 and self.current_epoch % 5 == 0:
                with torch.no_grad():
                    input_output_diff = (outputs - noisy_data).abs().mean()
                    output_target_diff = (outputs - clean_data).abs().mean()
                    input_target_diff = (noisy_data - clean_data).abs().mean()
                    
                    logger.info(f"[DIAGNOSTIC] Epoch {self.current_epoch}")
                    logger.info(f"  Input-Output diff:  {input_output_diff:.6f} (how much model changes input)")
                    logger.info(f"  Output-Target diff: {output_target_diff:.6f} (model error)")
                    logger.info(f"  Input-Target diff:  {input_target_diff:.6f} (baseline noise level)")
                    logger.info(f"  Output mean: {outputs.mean():.6f}, std: {outputs.std():.6f}")
                    logger.info(f"  Target mean: {clean_data.mean():.6f}, std: {clean_data.std():.6f}")
                    
                    # Is model doing better than just passing input through?
                    if output_target_diff < input_target_diff:
                        improvement = (1 - output_target_diff/input_target_diff) * 100
                        logger.info(f"  ✓ Model improving! {improvement:.1f}% better than input")
                    else:
                        logger.warning(f"  ✗ Model not helping - output is worse than input!")
            # === END DIAGNOSTIC BLOCK ===
            
            loss = self.loss_fn(outputs, clean_data)
            loss.backward()
            
            # ... rest of your existing code
                
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            batch_loss = loss.item()
            total_loss += batch_loss
            
            # Calculate running statistics
            running_avg_loss = total_loss / (batch_idx + 1)
            progress = 100.0 * batch_idx / num_batches
            time_elapsed = time.time() - start_time
            
            # Detailed iteration logging
            if batch_idx % log_interval == 0 or batch_idx == num_batches - 1:
                iter_time = time.time() - iter_start_time
                logger.info(
                    f"  Epoch {self.current_epoch:3d} | Iter [{batch_idx:5d}/{num_batches:5d}] ({progress:5.1f}%) | "
                    f"Loss: {batch_loss:.6f} | RunAvg: {running_avg_loss:.6f} | "
                    f"Time: {time_elapsed:.1f}s ({iter_time*1000:.1f}ms/iter)"
                )
                
                # Log to iteration CSV
                self._log_iteration_to_csv(
                    self.current_epoch, batch_idx, batch_loss, 
                    running_avg_loss, progress, time_elapsed
                )
        
        epoch_time = time.time() - start_time
        avg_loss = total_loss / num_batches
        
        logger.info("=" * 80)
        logger.info(f"EPOCH {self.current_epoch} SUMMARY:")
        logger.info(f"  Training Time: {epoch_time:.1f}s ({epoch_time/60:.2f}m)")
        logger.info(f"  Total Iterations: {num_batches:,}")
        logger.info(f"  Average Loss: {avg_loss:.6f}")
        logger.info(f"  Final Loss: {batch_loss:.6f}")
        logger.info(f"  Throughput: {num_batches/epoch_time:.1f} iter/s")
        logger.info("=" * 80)
        
        return avg_loss
    
    def validate_epoch(self) -> float:
        """Validate for one epoch with detailed loss analysis."""
        self.model.eval()
        sample_losses = []
        
        start_time = time.time()
        
        with torch.no_grad():
            for batch_idx, (noisy_data, clean_data) in enumerate(self.val_loader):
                noisy_data = noisy_data.to(self.device, non_blocking=True)
                clean_data = clean_data.to(self.device, non_blocking=True)
                
                outputs = self.model(noisy_data)
                loss = self.loss_fn(outputs, clean_data)
                sample_losses.append(loss.item())
            
            val_time = time.time() - start_time
            
            # Detailed loss statistics
            losses_arr = np.array(sample_losses)
            avg_loss = losses_arr.mean()
            
            logger.info("-" * 40)
            logger.info(f"VALIDATION SUMMARY:")
            logger.info(f"  Validation Time: {val_time:.1f}s")
            logger.info(f"  Val Batches: {len(sample_losses)}")
            logger.info(f"  Loss stats: mean={avg_loss:.6f}, std={losses_arr.std():.6f}")
            logger.info(f"  Loss range: min={losses_arr.min():.6f}, max={losses_arr.max():.6f}")
            
            # Flag outliers (batches with loss > 2x mean)
            outlier_threshold = avg_loss * 2
            outliers = np.where(losses_arr > outlier_threshold)[0]
            if len(outliers) > 0:
                logger.warning(f"  Outlier batches: {outliers.tolist()} with losses {losses_arr[outliers].tolist()}")
            
            logger.info("-" * 40)
            
            return avg_loss
        
    def save_checkpoint(self, epoch: int, is_best: bool = False) -> str:
        """
        Save model checkpoint.

        Args:
            epoch: Current epoch number
            is_best: Whether this is the best model so far

        Returns:
            Path to saved checkpoint file
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'best_val_loss': self.best_val_loss,
            'config': self.config.__dict__
        }
        
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:03d}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            self.best_model_path = best_path
            logger.info(f"Best model saved: {best_path}")
        
        return str(checkpoint_path)
    
    def _init_csv_files(self) -> None:
        """Initialize CSV files with headers."""
        # Epoch-level CSV
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'epoch', 'train_loss', 'val_loss', 'learning_rate', 
                'epoch_time_sec', 'best_val_loss', 'is_best_epoch'
            ])
        
        # Iteration-level CSV
        with open(self.iteration_csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'epoch', 'iteration', 'batch_loss', 'running_avg_loss', 
                'progress_percent', 'time_elapsed_sec'
            ])
    
    def _log_to_csv(self, epoch: int, train_loss: float, val_loss: float, 
                   learning_rate: float, epoch_time: float, is_best: bool) -> None:
        """Log epoch statistics to CSV."""
        with open(self.csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, train_loss, val_loss, learning_rate, 
                epoch_time, self.best_val_loss, is_best
            ])
    
    def _log_iteration_to_csv(self, epoch: int, iteration: int, batch_loss: float, 
                            running_avg_loss: float, progress_percent: float, 
                            time_elapsed: float) -> None:
        """Log iteration statistics to CSV."""
        with open(self.iteration_csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, iteration, batch_loss, running_avg_loss, 
                progress_percent, time_elapsed
            ])
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint."""
        logger.info(f"Loading checkpoint: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.learning_rates = checkpoint.get('learning_rates', [])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        logger.info(f"Resumed from epoch {self.current_epoch}, best val loss: {self.best_val_loss:.6f}")
    
    def evaluate_model(self, test_dataset: SFCWDataset, num_samples: int = 5) -> Dict[str, float]:
        """
        Evaluate model on test data.

        Args:
            test_dataset: Test dataset
            num_samples: Number of samples to visualize

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()

        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=True,
            num_workers=self.config.num_workers
        )
        
        total_loss = 0.0
        snr_improvements = []
        
        logger.info(f"Evaluating on {len(test_loader)} test samples...")
        
        with torch.no_grad():
            for batch_idx, (noisy_data, clean_data) in enumerate(test_loader):
                noisy_data = noisy_data.to(self.device)
                clean_data = clean_data.to(self.device)
                
                denoised_data = self.model(noisy_data)
                loss = self.loss_fn(denoised_data, clean_data)
                total_loss += loss.item()
                
                # Compute SNR improvement
                noisy_np = noisy_data.cpu().numpy()[0]
                clean_np = clean_data.cpu().numpy()[0]
                denoised_np = denoised_data.cpu().numpy()[0]
                
                snr_noisy = compute_snr(clean_np, noisy_np)
                snr_denoised = compute_snr(clean_np, denoised_np)
                snr_improvements.append(snr_denoised - snr_noisy)
                
                # Visualize first few samples
                if batch_idx < num_samples:
                    plot_path = self.plot_dir / f"test_sample_{batch_idx + 1}.png"
                    title = f"Test Sample {batch_idx + 1} (SNR improvement: {snr_improvements[-1]:.2f} dB)"
                    plot_denoising_results(noisy_np, clean_np, denoised_np, title=title, save_path=plot_path)
        
        metrics = {
            'test_loss': total_loss / len(test_loader),
            'avg_snr_improvement_db': np.mean(snr_improvements),
            'std_snr_improvement_db': np.std(snr_improvements),
            'num_test_samples': len(test_loader)
        }
        
        logger.info("=" * 60)
        logger.info("EVALUATION RESULTS")
        logger.info(f"  Test Loss: {metrics['test_loss']:.6f}")
        logger.info(f"  SNR Improvement: {metrics['avg_snr_improvement_db']:.2f} ± {metrics['std_snr_improvement_db']:.2f} dB")
        logger.info("=" * 60)
        
        return metrics
    
    def train(self, train_dataset: SFCWDataset, val_dataset: SFCWDataset,
              resume_from_checkpoint: Optional[str] = None) -> None:
        """
        Main training loop.
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            resume_from_checkpoint: Optional checkpoint path to resume from
        """
        logger.info("=" * 60)
        logger.info("STARTING TRAINING")
        logger.info(f"  Train samples: {len(train_dataset):,}")
        logger.info(f"  Val samples: {len(val_dataset):,}")
        logger.info(f"  Epochs: {self.config.num_epochs}")
        logger.info(f"  Batch size: {self.config.batch_size}")
        logger.info("=" * 60)
        
        # Resume if checkpoint provided
        if resume_from_checkpoint and Path(resume_from_checkpoint).exists():
            self.load_checkpoint(resume_from_checkpoint)
        
        # Setup data loaders
        self.setup_data_loaders(train_dataset, val_dataset)
        
        # Training loop
        start_time = time.time()
        patience_counter = 0
        
        for epoch in range(self.current_epoch, self.config.num_epochs):
            self.current_epoch = epoch + 1
            
            logger.info(f"\nEpoch {self.current_epoch}/{self.config.num_epochs}")
            logger.info("-" * 40)
            
            # Train
            epoch_start_time = time.time()
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate_epoch()
            self.val_losses.append(val_loss)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)
            epoch_time = time.time() - epoch_start_time
            
            # Check for best model
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                patience_counter = 0
                logger.info(f"*** NEW BEST MODEL *** Val loss: {val_loss:.6f}")
            else:
                patience_counter += 1
            
            # Log epoch summary
            logger.info("=" * 80)
            logger.info(f"EPOCH {self.current_epoch} COMPLETE:")
            logger.info(f"  Train Loss: {train_loss:.6f}")
            logger.info(f"  Val Loss:   {val_loss:.6f}")
            logger.info(f"  Best Val:   {self.best_val_loss:.6f}")
            logger.info(f"  Learning Rate: {current_lr:.2e}")
            logger.info(f"  Epoch Time: {epoch_time:.1f}s ({epoch_time/60:.2f}m)")
            logger.info(f"  Patience: {patience_counter}/{self.config.early_stopping_patience}")
            logger.info("=" * 80)
            
            # Log to CSV
            self._log_to_csv(self.current_epoch, train_loss, val_loss, 
                           current_lr, epoch_time, is_best)
            
            # Save checkpoint
            if self.current_epoch % self.config.checkpoint_interval == 0 or is_best:
                self.save_checkpoint(self.current_epoch, is_best=is_best)
            
            # Plot training curves
            if self.current_epoch % self.config.plot_interval == 0:
                plot_path = self.plot_dir / f"training_curves_epoch_{self.current_epoch:03d}.png"
                plot_training_curves(self.train_losses, self.val_losses, self.learning_rates, save_path=plot_path)
            
            # Early stopping
            if patience_counter >= self.config.early_stopping_patience:
                logger.info(f"Early stopping triggered after {patience_counter} epochs without improvement")
                break
            
            # Epoch summary
            logger.info(f"Summary: Train={train_loss:.6f}, Val={val_loss:.6f}, LR={current_lr:.2e}, Best={self.best_val_loss:.6f}")
        
        total_time = time.time() - start_time
        logger.info(f"\nTraining completed in {total_time/60:.1f} minutes")
        logger.info(f"Best validation loss: {self.best_val_loss:.6f}")

        # Final training curves
        plot_path = self.plot_dir / "training_curves_final.png"
        plot_training_curves(self.train_losses, self.val_losses, self.learning_rates, save_path=plot_path)