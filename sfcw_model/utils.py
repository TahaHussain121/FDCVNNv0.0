"""
Utility functions for SFCW radar denoising.

Contains:
- Complex-valued operations (activation, dropout)
- Loss functions
- Visualization utilities
- SNR computation
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def Log_Magnitude(z: torch.Tensor) -> torch.Tensor:
    """
    Complex activation function using log magnitude scaling.
    
    Applies: z * log(1 + |z|) / |z|
    
    This preserves the phase while applying a soft compression to the magnitude,
    which helps with training stability for complex-valued networks.
    
    Args:
        z: Complex-valued tensor
        
    Returns:
        Activated complex tensor with same shape
    """
    eps = 1e-7
    magnitude = torch.abs(z) + eps
    log_mag = torch.log1p(magnitude)  # log(1 + |z|)
    return z * (log_mag / magnitude)


class ComplexDropout(nn.Module):
    """
    Dropout layer for complex-valued tensors.
    
    Drops entire complex values (both real and imaginary parts together)
    to maintain the relationship between real and imaginary components.
    """
    
    def __init__(self, p: float = 0.5):
        """
        Initialize complex dropout.
        
        Args:
            p: Dropout probability
        """
        super().__init__()
        self.p = p
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply dropout to complex tensor.
        
        Args:
            x: Complex-valued input tensor
            
        Returns:
            Tensor with dropout applied
        """
        if not self.training or self.p == 0:
            return x
        
        # Create mask based on magnitude (drop entire complex values)
        mask = torch.rand_like(x.real) > self.p
        mask = mask.to(x.dtype)
        
        # Scale by 1/(1-p) to maintain expected value
        scale = 1.0 / (1.0 - self.p)
        
        return x * mask * scale


def complex_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute scale-invariant MSE loss for complex-valued signals.
    
    Normalizes by target power to handle very small values (e.g., 1e-5)
    and ensure healthy gradient magnitudes.
    
    Loss interpretation:
        - 1.0 = 100% relative error
        - 0.01 = 1% relative error
        - 0.0001 = 0.01% relative error

    Args:
        pred: Predicted tensor with shape (B, 2, L) where dim 1 is [real, imag]
        target: Target tensor with same shape

    Returns:
        Scalar MSE loss (normalized by target power)
    """
    # Compute MSE
    mse = torch.mean((pred - target) ** 2)
    
    # Normalize by target power for scale invariance
    target_power = torch.mean(target ** 2) + 1e-12
    
    return mse / target_power


def complex_mse_loss_absolute(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute standard (non-normalized) MSE loss for complex-valued signals.
    
    Use this if you need absolute error values for comparison or if your
    data is already normalized.

    Args:
        pred: Predicted tensor with shape (B, 2, L) where dim 1 is [real, imag]
        target: Target tensor with same shape

    Returns:
        Scalar MSE loss (absolute)
    """
    return torch.mean((pred - target) ** 2)


def complex_mag_phase_loss(pred: torch.Tensor, target: torch.Tensor, 
                           mag_weight: float = 1.0, phase_weight: float = 0.1) -> torch.Tensor:
    """
    Compute loss in magnitude and phase space separately.
    
    This explicitly preserves both:
    - Magnitude: Direct MSE (appropriate for normalized data)
    - Phase: Wrapped phase difference to handle ±π discontinuities
    
    For radar signals, both are critical:
    - Magnitude → target strength/RCS
    - Phase → range/distance information

    Args:
        pred: Predicted tensor with shape (B, 2, L) where dim 1 is [real, imag]
        target: Target tensor with same shape
        mag_weight: Weight for magnitude loss component
        phase_weight: Weight for phase loss component

    Returns:
        Combined magnitude and phase loss
    """
    # Convert to complex
    pred_complex = torch.complex(pred[:, 0], pred[:, 1])
    target_complex = torch.complex(target[:, 0], target[:, 1])
    
    # Magnitude loss (simple MSE - data is already normalized)
    pred_mag = torch.abs(pred_complex)
    target_mag = torch.abs(target_complex)
    mag_loss = torch.mean((pred_mag - target_mag) ** 2)
    
    # Phase loss (only where signal is significant)
    # Mask out low-magnitude regions where phase is unreliable/undefined
    mag_threshold = target_mag.max() * 0.01  # 1% of max
    phase_mask = target_mag > mag_threshold
    
    # Wrapped phase difference
    phase_diff = torch.angle(pred_complex) - torch.angle(target_complex)
    phase_diff = torch.atan2(torch.sin(phase_diff), torch.cos(phase_diff))
    
    # Masked phase loss
    if phase_mask.sum() > 0:
        phase_loss = torch.mean(phase_diff[phase_mask] ** 2)
    else:
        phase_loss = torch.mean(phase_diff ** 2)
    
    # Normalize phase loss to similar scale (phase is in radians, max error ~π²≈10)
    phase_loss = phase_loss / (torch.pi ** 2)
    
    return mag_weight * mag_loss + phase_weight * phase_loss


def compute_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """
    Compute Signal-to-Noise Ratio in dB.

    SNR = 10 * log10(signal_power / noise_power)

    Args:
        clean: Clean signal with shape (2, L) - [real, imag]
        noisy: Noisy signal with same shape

    Returns:
        SNR in dB
    """
    # Convert to complex for proper power computation
    clean_complex = clean[0] + 1j * clean[1]
    noisy_complex = noisy[0] + 1j * noisy[1]

    # Compute noise as difference
    noise = noisy_complex - clean_complex

    # Compute powers
    signal_power = np.mean(np.abs(clean_complex) ** 2)
    noise_power = np.mean(np.abs(noise) ** 2)

    # Avoid division by zero
    if noise_power < 1e-10:
        return float('inf')

    snr_db = 10 * np.log10(signal_power / noise_power)
    return snr_db


def plot_denoising_results(
    noisy: np.ndarray,
    clean: np.ndarray,
    denoised: np.ndarray,
    title: str = "Denoising Results",
    save_path: Optional[str] = None,
    show_phase: bool = True
) -> None:
    """
    Plot comparison of noisy, clean, and denoised signals.
    
    Args:
        noisy: Noisy input with shape (2, L) - [real, imag]
        clean: Clean target with shape (2, L)
        denoised: Denoised output with shape (2, L)
        title: Plot title
        save_path: Path to save the figure
        show_phase: Whether to show phase plots
    """
    # Convert to complex
    noisy_complex = noisy[0] + 1j * noisy[1]
    clean_complex = clean[0] + 1j * clean[1]
    denoised_complex = denoised[0] + 1j * denoised[1]
    
    freq_bins = np.arange(len(noisy_complex))
    
    if show_phase:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        axes = axes.reshape(1, -1)
    
    # Magnitude plots
    axes[0, 0].plot(freq_bins, np.abs(noisy_complex), 'b-', alpha=0.7, label='Noisy')
    axes[0, 0].set_title('Noisy Input (Magnitude)')
    axes[0, 0].set_xlabel('Frequency Bin')
    axes[0, 0].set_ylabel('Magnitude')
    axes[0, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(freq_bins, np.abs(clean_complex), 'g-', alpha=0.7, label='Clean')
    axes[0, 1].set_title('Clean Target (Magnitude)')
    axes[0, 1].set_xlabel('Frequency Bin')
    axes[0, 1].set_ylabel('Magnitude')
    axes[0, 1].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[0, 2].plot(freq_bins, np.abs(denoised_complex), 'r-', alpha=0.7, label='Denoised')
    axes[0, 2].plot(freq_bins, np.abs(clean_complex), 'g--', alpha=0.5, label='Clean (ref)')
    axes[0, 2].set_title('Denoised Output (Magnitude)')
    axes[0, 2].set_xlabel('Frequency Bin')
    axes[0, 2].set_ylabel('Magnitude')
    axes[0, 2].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Phase plots
    if show_phase:
        axes[1, 0].plot(freq_bins, np.angle(noisy_complex), 'b-', alpha=0.7)
        axes[1, 0].set_title('Noisy Input (Phase)')
        axes[1, 0].set_xlabel('Frequency Bin')
        axes[1, 0].set_ylabel('Phase (rad)')
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(freq_bins, np.angle(clean_complex), 'g-', alpha=0.7)
        axes[1, 1].set_title('Clean Target (Phase)')
        axes[1, 1].set_xlabel('Frequency Bin')
        axes[1, 1].set_ylabel('Phase (rad)')
        axes[1, 1].grid(True, alpha=0.3)
        
        axes[1, 2].plot(freq_bins, np.angle(denoised_complex), 'r-', alpha=0.7, label='Denoised')
        axes[1, 2].plot(freq_bins, np.angle(clean_complex), 'g--', alpha=0.5, label='Clean (ref)')
        axes[1, 2].set_title('Denoised Output (Phase)')
        axes[1, 2].set_xlabel('Frequency Bin')
        axes[1, 2].set_ylabel('Phase (rad)')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Plot saved: {save_path}")
    
    plt.close()


def plot_training_curves(
    train_losses: list,
    val_losses: list,
    learning_rates: list,
    save_path: Optional[str] = None
) -> None:
    """
    Plot training and validation loss curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        learning_rates: List of learning rates per epoch
        save_path: Path to save the figure
    """
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss curves
    ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='Training')
    ax1.plot(epochs, val_losses, 'r-', linewidth=2, label='Validation')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss (Relative MSE)')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Learning rate
    ax2.plot(epochs, learning_rates, 'g-', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Learning Rate')
    ax2.set_title('Learning Rate Schedule')
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training curves saved: {save_path}")
    
    plt.close()