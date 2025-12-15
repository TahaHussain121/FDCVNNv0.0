#!/usr/bin/env python3
"""
Quick script to check data statistics and identify potential issues.
Includes data similarity check to detect data leakage.
"""

import sys
from pathlib import Path

# Add parent directory to path to import sfcw_model
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from sfcw_model.dataset import SFCWDataset
from sfcw_model.config import TrainingConfig

# Use minimal configuration to load just a small sample
config = TrainingConfig.fast_training()
config.model_range = (1, 10)  # A few models
config.configs = ['original']  # Just one configuration

print("=" * 60)
print("LOADING DATASETS WITH MODEL-LEVEL SPLIT")
print("=" * 60)

train_ds, val_ds, test_ds = SFCWDataset.load_and_split(
    data_path=config.data_path,
    model_range=config.model_range,
    configs=config.configs,
    normalize=True  # Check with normalization enabled
)

print(f"\nDataset sizes:")
print(f"  Train: {len(train_ds)}")
print(f"  Val: {len(val_ds)}")
print(f"  Test: {len(test_ds)}")

# ============================================================
# CHECK MODEL SPLIT (NO OVERLAP)
# ============================================================
print("\n" + "=" * 60)
print("MODEL SPLIT CHECK")
print("=" * 60)

# Extract models from train_models/val_models/test_models attributes
train_models = set(train_ds.train_models) if hasattr(train_ds, 'train_models') else set()
val_models = set(val_ds.val_models) if hasattr(val_ds, 'val_models') else set()
test_models = set(test_ds.test_models) if hasattr(test_ds, 'test_models') else set()

print(f"Train models: {sorted(train_models)}")
print(f"Val models: {sorted(val_models)}")
print(f"Test models: {sorted(test_models)}")

overlap_train_val = train_models & val_models
overlap_train_test = train_models & test_models
overlap_val_test = val_models & test_models

print(f"\nOverlap check:")
print(f"  Train ∩ Val: {overlap_train_val if overlap_train_val else 'None ✓'}")
print(f"  Train ∩ Test: {overlap_train_test if overlap_train_test else 'None ✓'}")
print(f"  Val ∩ Test: {overlap_val_test if overlap_val_test else 'None ✓'}")

if overlap_train_val or overlap_train_test or overlap_val_test:
    print("\n⚠️  WARNING: Data leakage detected! Models overlap between splits!")
elif not train_models or not val_models or not test_models:
    print("\n⚠️  NOTE: Current dataset splits at SAMPLE level, not MODEL level.")
    print("     Samples from the same model can appear in different splits.")
    print("     This is the current implementation behavior.")
else:
    print("\n✓ No data leakage - splits are clean")

# ============================================================
# CHECK DATA SIMILARITY (NOISY vs CLEAN)
# ============================================================
print("\n" + "=" * 60)
print("DATA SIMILARITY CHECK (NOISY vs CLEAN)")
print("=" * 60)

num_samples = min(10, len(train_ds))
print(f"Checking first {num_samples} training samples...\n")

all_diffs = []
all_correlations = []

for i in range(num_samples):
    noisy, clean = train_ds[i]
    
    # Compute difference
    diff = (noisy - clean).abs()
    mean_diff = diff.mean().item()
    max_diff = diff.max().item()
    all_diffs.append(mean_diff)
    
    # Compute correlation
    noisy_flat = noisy.flatten()
    clean_flat = clean.flatten()
    correlation = torch.corrcoef(torch.stack([noisy_flat, clean_flat]))[0, 1].item()
    all_correlations.append(correlation)
    
    # Relative difference
    clean_norm = clean.abs().mean().item()
    relative_diff = mean_diff / (clean_norm + 1e-10)
    
    print(f"Sample {i}:")
    print(f"  Mean |noisy - clean|: {mean_diff:.6e}")
    print(f"  Max |noisy - clean|: {max_diff:.6e}")
    print(f"  Relative diff: {relative_diff:.2%}")
    print(f"  Correlation: {correlation:.6f}")
    
    if mean_diff < 1e-6:
        print(f"  ⚠️  WARNING: Noisy and clean are nearly identical!")
    print()

print("-" * 40)
print(f"Average mean difference: {np.mean(all_diffs):.6e}")
print(f"Average correlation: {np.mean(all_correlations):.6f}")

if np.mean(all_diffs) < 1e-6:
    print("\n⚠️  PROBLEM: Noisy and clean data are almost identical!")
    print("   This explains the extremely low loss values.")
    print("   Check if you're loading the correct files.")
elif np.mean(all_correlations) > 0.99:
    print("\n⚠️  WARNING: Very high correlation between noisy and clean.")
    print("   The denoising task might be too easy.")
else:
    print("\n✓ Data looks reasonable - noisy and clean are different")

# ============================================================
# CHECK INDIVIDUAL SAMPLES
# ============================================================
print("\n" + "=" * 60)
print("SAMPLE STATISTICS")
print("=" * 60)

for i in range(min(3, len(train_ds))):
    noisy, clean = train_ds[i]
    
    print(f"\nSample {i}:")
    print(f"  Noisy shape: {noisy.shape}")
    print(f"  Clean shape: {clean.shape}")
    
    # Check for NaN/Inf
    print(f"  Noisy has NaN: {torch.isnan(noisy).any()}, Inf: {torch.isinf(noisy).any()}")
    print(f"  Clean has NaN: {torch.isnan(clean).any()}, Inf: {torch.isinf(clean).any()}")
    
    # Stats
    print(f"  Noisy range: [{noisy.min():.6f}, {noisy.max():.6f}]")
    print(f"  Noisy mean/std: {noisy.mean():.6f} / {noisy.std():.6f}")
    print(f"  Clean range: [{clean.min():.6f}, {clean.max():.6f}]")
    print(f"  Clean mean/std: {clean.mean():.6f} / {clean.std():.6f}")
    
    # Magnitude
    noisy_mag = torch.sqrt(noisy[0]**2 + noisy[1]**2)
    clean_mag = torch.sqrt(clean[0]**2 + clean[1]**2)
    print(f"  Noisy magnitude: [{noisy_mag.min():.6f}, {noisy_mag.max():.6f}]")
    print(f"  Clean magnitude: [{clean_mag.min():.6f}, {clean_mag.max():.6f}]")

# ============================================================
# CHECK NOISE DISTRIBUTION (MONTE CARLO PROPERTIES)
# ============================================================
print("\n" + "=" * 60)
print("NOISE DISTRIBUTION ANALYSIS")
print("=" * 60)

print("\nAnalyzing noise properties from first 100 samples...")

all_noise_real = []
all_noise_imag = []

for i in range(min(100, len(train_ds))):
    noisy, clean = train_ds[i]
    noise = noisy - clean

    # Collect real and imaginary noise samples
    all_noise_real.extend(noise[0].numpy().flatten())
    all_noise_imag.extend(noise[1].numpy().flatten())

all_noise_real = np.array(all_noise_real)
all_noise_imag = np.array(all_noise_imag)

print(f"\nNoise Statistics (Real part):")
print(f"  Mean: {all_noise_real.mean():.6e} (should be ≈ 0 for zero-mean noise)")
print(f"  Std: {all_noise_real.std():.6e}")
print(f"  Min: {all_noise_real.min():.6e}")
print(f"  Max: {all_noise_real.max():.6e}")
print(f"  Skewness: {((all_noise_real - all_noise_real.mean())**3).mean() / all_noise_real.std()**3:.6f} (should be ≈ 0 for Gaussian)")
print(f"  Kurtosis: {((all_noise_real - all_noise_real.mean())**4).mean() / all_noise_real.std()**4:.6f} (should be ≈ 3 for Gaussian)")

print(f"\nNoise Statistics (Imaginary part):")
print(f"  Mean: {all_noise_imag.mean():.6e} (should be ≈ 0 for zero-mean noise)")
print(f"  Std: {all_noise_imag.std():.6e}")
print(f"  Min: {all_noise_imag.min():.6e}")
print(f"  Max: {all_noise_imag.max():.6e}")
print(f"  Skewness: {((all_noise_imag - all_noise_imag.mean())**3).mean() / all_noise_imag.std()**3:.6f}")
print(f"  Kurtosis: {((all_noise_imag - all_noise_imag.mean())**4).mean() / all_noise_imag.std()**4:.6f}")

# Check if Gaussian
print(f"\nGaussian Check:")
print(f"  Real part mean ≈ 0: {'✓' if abs(all_noise_real.mean()) < 0.01 else '✗'}")
print(f"  Imag part mean ≈ 0: {'✓' if abs(all_noise_imag.mean()) < 0.01 else '✗'}")
print(f"  Real skewness ≈ 0: {'✓' if abs(((all_noise_real - all_noise_real.mean())**3).mean() / all_noise_real.std()**3) < 0.5 else '✗'}")
print(f"  Real kurtosis ≈ 3: {'✓' if abs(((all_noise_real - all_noise_real.mean())**4).mean() / all_noise_real.std()**4 - 3) < 1 else '✗'}")

print("\n📊 CONCLUSION:")
if abs(all_noise_real.mean()) < 0.01 and abs(all_noise_imag.mean()) < 0.01:
    print("  ✓ Noise is zero-mean (good for deep learning)")
if abs(all_noise_real.std() - all_noise_imag.std()) < 0.1 * all_noise_real.std():
    print("  ✓ Real and Imaginary noise have similar variance (isotropic)")
print("  Note: Monte Carlo noise typically has Gaussian properties")
print("        Your model treats all statistically similar noise the same way!")

print("\n" + "=" * 60)
print("DATA CHECK COMPLETE")
print("=" * 60)