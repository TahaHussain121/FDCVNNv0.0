#!/usr/bin/env python3
"""
Debug script to trace where noisy data becomes zeros.
"""

import h5py
import numpy as np
import torch
import os

data_path = '/mnt/home/taha.hussain@ad.five-d.ai/Dataset/data/dataset'
model = 'model_001'
config = 'original'
noisy_file = os.path.join(data_path, model, config, 'data_1e+05.h5')
clean_file = os.path.join(data_path, model, config, 'data_1e+07.h5')

print("=" * 60)
print("STEP 1: Load from H5 files")
print("=" * 60)

with h5py.File(noisy_file, 'r') as f:
    noisy_signal = f['raw_signal'][:]
with h5py.File(clean_file, 'r') as f:
    clean_signal = f['raw_signal'][:]

print(f"Noisy shape: {noisy_signal.shape}")
print(f"Clean shape: {clean_signal.shape}")
print(f"Noisy mean: {noisy_signal.mean()}")
print(f"Clean mean: {clean_signal.mean()}")
print(f"Noisy has data: {np.abs(noisy_signal).max() > 0}")
print(f"Clean has data: {np.abs(clean_signal).max() > 0}")

print("\n" + "=" * 60)
print("STEP 2: Reshape")
print("=" * 60)

freq_bins = 128
noisy_reshaped = noisy_signal.reshape(-1, freq_bins)
clean_reshaped = clean_signal.reshape(-1, freq_bins)

print(f"Noisy reshaped shape: {noisy_reshaped.shape}")
print(f"Clean reshaped shape: {clean_reshaped.shape}")
print(f"Noisy mean: {noisy_reshaped.mean()}")
print(f"Clean mean: {clean_reshaped.mean()}")
print(f"Noisy abs max: {np.abs(noisy_reshaped).max()}")
print(f"Clean abs max: {np.abs(clean_reshaped).max()}")

print("\n" + "=" * 60)
print("STEP 3: Stack real/imag")
print("=" * 60)

noisy_stacked = np.stack([noisy_reshaped.real, noisy_reshaped.imag], axis=1)
clean_stacked = np.stack([clean_reshaped.real, clean_reshaped.imag], axis=1)

print(f"Noisy stacked shape: {noisy_stacked.shape}")
print(f"Clean stacked shape: {clean_stacked.shape}")
print(f"Noisy stacked mean: {noisy_stacked.mean()}")
print(f"Clean stacked mean: {clean_stacked.mean()}")
print(f"Noisy stacked abs max: {np.abs(noisy_stacked).max()}")
print(f"Clean stacked abs max: {np.abs(clean_stacked).max()}")

print("\n" + "=" * 60)
print("STEP 4: Convert to tensors")
print("=" * 60)

noisy_tensor = torch.from_numpy(noisy_stacked).float()
clean_tensor = torch.from_numpy(clean_stacked).float()

print(f"Noisy tensor shape: {noisy_tensor.shape}")
print(f"Clean tensor shape: {clean_tensor.shape}")
print(f"Noisy tensor mean: {noisy_tensor.mean().item()}")
print(f"Clean tensor mean: {clean_tensor.mean().item()}")
print(f"Noisy tensor abs max: {noisy_tensor.abs().max().item()}")
print(f"Clean tensor abs max: {clean_tensor.abs().max().item()}")

print("\n" + "=" * 60)
print("STEP 5: Normalization")
print("=" * 60)

noisy_abs_max = noisy_tensor.abs().max().item()
clean_abs_max = clean_tensor.abs().max().item()
scale_factor = max(noisy_abs_max, clean_abs_max)

print(f"Noisy abs max: {noisy_abs_max:.6e}")
print(f"Clean abs max: {clean_abs_max:.6e}")
print(f"Scale factor: {scale_factor:.6e}")

noisy_normalized = noisy_tensor / scale_factor
clean_normalized = clean_tensor / scale_factor

print(f"Noisy normalized mean: {noisy_normalized.mean().item()}")
print(f"Clean normalized mean: {clean_normalized.mean().item()}")
print(f"Noisy normalized abs max: {noisy_normalized.abs().max().item()}")
print(f"Clean normalized abs max: {clean_normalized.abs().max().item()}")
print(f"Noisy normalized min/max: {noisy_normalized.min().item():.6f} / {noisy_normalized.max().item():.6f}")
print(f"Clean normalized min/max: {clean_normalized.min().item():.6f} / {clean_normalized.max().item():.6f}")

print("\n" + "=" * 60)
print("STEP 6: Check first sample")
print("=" * 60)

print(f"First noisy sample shape: {noisy_normalized[0].shape}")
print(f"First noisy sample min/max: {noisy_normalized[0].min().item():.6f} / {noisy_normalized[0].max().item():.6f}")
print(f"First noisy sample mean: {noisy_normalized[0].mean().item():.6e}")
print(f"First noisy sample std: {noisy_normalized[0].std().item():.6e}")
print(f"First noisy real part[:5]: {noisy_normalized[0, 0, :5]}")
print(f"First noisy imag part[:5]: {noisy_normalized[0, 1, :5]}")

print(f"\nFirst clean sample shape: {clean_normalized[0].shape}")
print(f"First clean sample min/max: {clean_normalized[0].min().item():.6f} / {clean_normalized[0].max().item():.6f}")
print(f"First clean sample mean: {clean_normalized[0].mean().item():.6e}")
print(f"First clean sample std: {clean_normalized[0].std().item():.6e}")
print(f"First clean real part[:5]: {clean_normalized[0, 0, :5]}")
print(f"First clean imag part[:5]: {clean_normalized[0, 1, :5]}")

print("\n" + "=" * 60)
print("CONCLUSION")
print("=" * 60)

if noisy_normalized.abs().max().item() > 0:
    print("✓ Noisy data is NOT all zeros!")
    print("  The issue must be in the dataset class or the check script.")
else:
    print("✗ Noisy data IS all zeros after normalization!")
    print("  BUG FOUND in normalization process!")
