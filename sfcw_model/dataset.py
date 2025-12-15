"""
Dataset loader for SFCW radar data from HDF5 files.

MODEL-LEVEL SPLIT with NORMALIZATION:
- Splits by model_id, not by individual samples
- Ensures train/val/test contain completely different scenes
- Normalizes data to [-1, 1] range for stable training
- Provides realistic generalization metrics
- No data leakage between splits

Optimized for fast loading with:
- Parallel file loading using ThreadPoolExecutor
- Pre-converted tensors (no per-sample conversion overhead)
"""

import os
import h5py
import torch
import numpy as np
import logging
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch.utils.data import Dataset
from typing import Optional, List, Tuple, Dict, Any

logger = logging.getLogger(__name__)


class SFCWDataset(Dataset):
    """
    Dataset for SFCW radar data from HDF5 files.
    
    MODEL-LEVEL SPLITTING with NORMALIZATION:
    - Splits data by model_id to ensure no data leakage
    - Train/val/test contain completely different scenes
    - Data normalized to [-1, 1] range for stable training
    - Scale factor saved for denormalization at inference
    
    Loads complex frequency domain data for denoising tasks.
    Handles multiple models (1-1400), configurations (original, aug1-4).
    Uses data_1e+05.h5 as noisy input and data_1e+07.h5 as clean target.
    """
    
    def __init__(
        self,
        data_path: str,
        model_range: Optional[Tuple[int, int]] = None,
        configs: Optional[List[str]] = None,
        split: str = 'train',
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        num_workers: int = 8,
        normalize: bool = True,
        scale_factor: Optional[float] = None
    ):
        """
        Initialize the SFCW dataset.

        Args:
            data_path: Path to dataset directory
            model_range: Tuple (start, end) for model range. If None, uses (1, 1400)
            configs: List of configurations. If None, uses all
            split: 'train', 'val', or 'test'
            train_ratio: Ratio of models for training
            val_ratio: Ratio of models for validation
            seed: Random seed for reproducible splitting
            num_workers: Number of workers for parallel loading
            normalize: Whether to normalize data to [-1, 1] range
            scale_factor: Pre-computed scale factor (use train's scale for val/test)
        """
        logger.info(f"Initializing SFCWDataset (split={split}, normalize={normalize})")
        
        self.data_path = data_path
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = 1.0 - train_ratio - val_ratio
        self.num_workers = num_workers
        self.normalize = normalize
        self.scale_factor = scale_factor  # Will be computed if None and normalize=True

        # Set random seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.seed = seed
        
        # Default configurations
        if model_range is None:
            model_range = (1, 1400)
            logger.info("Using default model range (1, 1400)")
        else:
            logger.info(f"Using model range {model_range}")
            
        if configs is None:
            configs = ['original', 'aug1', 'aug2', 'aug3', 'aug4']
            logger.info("Using all configurations")
        else:
            logger.info(f"Using configurations: {configs}")
            
        self.model_range = model_range
        self.configs = configs
        
        # Fixed sample counts
        self.noisy_sample = 'data_1e+05.h5'
        self.clean_sample = 'data_1e+07.h5'
        
        # File info for debugging
        self.file_info = []
        
        # Model split info
        self.train_models = []
        self.val_models = []
        self.test_models = []
        
        # Load data
        self._load_data()
    
    def _get_model_split(self, model_ids: List[int]) -> Tuple[List[int], List[int], List[int]]:
        """
        Split model IDs into train/val/test sets.
        
        Args:
            model_ids: List of all model IDs
            
        Returns:
            Tuple of (train_model_ids, val_model_ids, test_model_ids)
        """
        np.random.seed(self.seed)
        
        model_ids = np.array(sorted(set(model_ids)))
        np.random.shuffle(model_ids)
        
        num_models = len(model_ids)
        train_size = int(self.train_ratio * num_models)
        val_size = int(self.val_ratio * num_models)
        
        train_models = model_ids[:train_size].tolist()
        val_models = model_ids[train_size:train_size + val_size].tolist()
        test_models = model_ids[train_size + val_size:].tolist()
        
        logger.info(f"Model-level split:")
        logger.info(f"  Train: {len(train_models)} models")
        logger.info(f"  Val: {len(val_models)} models")
        logger.info(f"  Test: {len(test_models)} models")
        
        return train_models, val_models, test_models
    
    def _load_file_pair(self, args: Tuple[str, str, str, str, int]) -> Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
        """
        Load a single file pair (for parallel execution).

        Args:
            args: Tuple of (noisy_path, clean_path, model_name, config, model_id)

        Returns:
            Tuple of (noisy_data, clean_data, file_info) or None if failed
        """
        noisy_path, clean_path, model_name, config, model_id = args
        
        try:
            with h5py.File(noisy_path, 'r') as f:
                noisy_signal = f['raw_signal'][:]
            
            with h5py.File(clean_path, 'r') as f:
                clean_signal = f['raw_signal'][:]
            
            # Reshape: (B, Tx, Rx, 1, 128) -> (B*Tx*Rx, 128)
            B, Tx, Rx, _, freq_bins = noisy_signal.shape
            noisy_reshaped = noisy_signal.reshape(-1, freq_bins)
            clean_reshaped = clean_signal.reshape(-1, freq_bins)
            
            if noisy_reshaped.shape != clean_reshaped.shape:
                logger.warning(f"Shape mismatch for {model_name}/{config}")
                return None
            
            file_info = {
                'model': model_name,
                'model_id': model_id,
                'config': config,
                'shape': noisy_reshaped.shape,
                'noisy_path': noisy_path,
                'clean_path': clean_path
            }
            
            return noisy_reshaped, clean_reshaped, file_info
            
        except Exception as e:
            logger.error(f"Error loading {model_name}/{config}: {e}")
            return None
    
    def _load_data(self) -> None:
        """Load data for the current split."""
        logger.info(f"Loading SFCW data for models {self.model_range[0]}-{self.model_range[1]}")
        logger.info(f"Configurations: {self.configs}")
        logger.info(f"Using {self.num_workers} workers for parallel loading")
        
        # Build list of all file pairs
        all_file_pairs = []
        all_model_ids = []
        
        for model_id in range(self.model_range[0], self.model_range[1] + 1):
            model_name = f"model_{model_id:03d}"
            for config in self.configs:
                noisy_path = os.path.join(self.data_path, model_name, config, self.noisy_sample)
                clean_path = os.path.join(self.data_path, model_name, config, self.clean_sample)
                
                if os.path.exists(noisy_path) and os.path.exists(clean_path):
                    all_file_pairs.append((noisy_path, clean_path, model_name, config, model_id))
                    all_model_ids.append(model_id)
        
        logger.info(f"Found {len(all_file_pairs)} valid file pairs total")
        
        if not all_file_pairs:
            raise ValueError("No valid file pairs found! Check your data path and file structure.")
        
        # Split models
        unique_model_ids = sorted(set(all_model_ids))
        self.train_models, self.val_models, self.test_models = self._get_model_split(unique_model_ids)
        
        # Get target models for current split
        if self.split == 'train':
            target_models = set(self.train_models)
        elif self.split == 'val':
            target_models = set(self.val_models)
        else:
            target_models = set(self.test_models)
        
        # Filter file pairs for current split
        file_pairs = [fp for fp in all_file_pairs if fp[4] in target_models]
        logger.info(f"Loading {len(file_pairs)} file pairs for '{self.split}' split")
        
        # Load files in parallel
        all_noisy_data = []
        all_clean_data = []
        loaded_count = 0
        
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {executor.submit(self._load_file_pair, fp): fp for fp in file_pairs}
            
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    noisy, clean, file_info = result
                    all_noisy_data.append(noisy)
                    all_clean_data.append(clean)
                    self.file_info.append(file_info)
                    loaded_count += 1
                    
                    if loaded_count % 50 == 0:
                        logger.info(f"Loaded {loaded_count}/{len(file_pairs)} file pairs...")
        
        if not all_noisy_data:
            raise ValueError(f"Failed to load any data for '{self.split}' split!")
        
        logger.info(f"Successfully loaded {loaded_count}/{len(file_pairs)} file pairs")
        
        # Concatenate
        logger.info("Concatenating data...")
        all_noisy_np = np.concatenate(all_noisy_data, axis=0)
        all_clean_np = np.concatenate(all_clean_data, axis=0)

        # Convert to tensors (real/imag stacked) - efficient conversion
        logger.info("Converting to tensors...")
        # Stack real and imaginary parts as separate arrays first
        noisy_stacked = np.stack([all_noisy_np.real, all_noisy_np.imag], axis=1)
        clean_stacked = np.stack([all_clean_np.real, all_clean_np.imag], axis=1)

        # Single conversion to torch tensor
        noisy_tensor = torch.from_numpy(noisy_stacked).float()
        clean_tensor = torch.from_numpy(clean_stacked).float()
        
        # Normalize if requested
        if self.normalize:
            self._normalize_data(noisy_tensor, clean_tensor)
        else:
            self.noisy_data = noisy_tensor
            self.clean_data = clean_tensor
            self.scale_factor = 1.0
        
        logger.info(f"'{self.split}' split: {self.noisy_data.shape[0]:,} samples, shape {tuple(self.noisy_data.shape)}")
        logger.info(f"Scale factor: {self.scale_factor:.6e}")
    
    def _normalize_data(self, noisy_tensor: torch.Tensor, clean_tensor: torch.Tensor) -> None:
        """
        Normalize data to approximately [-1, 1] range.

        For training set: computes scale factor from NOISY data only
        For val/test: uses provided scale factor from training set
        
        Using noisy max ensures consistent scaling since noisy always has
        higher magnitude than clean (noise adds energy).

        Args:
            noisy_tensor: Noisy data tensor (N, 2, 128)
            clean_tensor: Clean data tensor (N, 2, 128)
        """
        if self.scale_factor is None:
            # Use ONLY noisy max for scale factor (more consistent across models)
            self.scale_factor = noisy_tensor.abs().max().item()
            logger.info(f"Computed scale factor from noisy data: {self.scale_factor:.6e}")
        else:
            logger.info(f"Using provided scale factor: {self.scale_factor:.6e}")
        
        # Normalize both by the same factor
        self.noisy_data = noisy_tensor / self.scale_factor
        self.clean_data = clean_tensor / self.scale_factor
        
        # Log normalized ranges
        logger.info(f"After normalization:")
        logger.info(f"  Noisy range: [{self.noisy_data.min():.4f}, {self.noisy_data.max():.4f}]")
        logger.info(f"  Clean range: [{self.clean_data.min():.4f}, {self.clean_data.max():.4f}]")
        logger.info(f"  Clean/Noisy ratio: {self.clean_data.abs().max() / self.noisy_data.abs().max():.4f}")
    
    def denormalize(self, data: torch.Tensor) -> torch.Tensor:
        """
        Denormalize data back to original scale.
        
        Use this on model outputs to get back to original radar values.
        
        Args:
            data: Normalized tensor
            
        Returns:
            Denormalized tensor in original scale
        """
        return data * self.scale_factor
    
    def __len__(self) -> int:
        return self.noisy_data.shape[0]
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.noisy_data[idx], self.clean_data[idx]
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """Get information about the loaded dataset."""
        return {
            'split': self.split,
            'num_samples': len(self),
            'data_shape': tuple(self.noisy_data.shape),
            'dtype': str(self.noisy_data.dtype),
            'num_file_pairs': len(self.file_info),
            'model_range': self.model_range,
            'configs': self.configs,
            'train_models': len(self.train_models),
            'val_models': len(self.val_models),
            'test_models': len(self.test_models),
            'normalized': self.normalize,
            'scale_factor': self.scale_factor,
            'split_ratios': {
                'train': self.train_ratio,
                'val': self.val_ratio,
                'test': self.test_ratio
            }
        }
    
    @classmethod
    def load_and_split(
        cls,
        data_path: str,
        model_range: Optional[Tuple[int, int]] = None,
        configs: Optional[List[str]] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        num_workers: int = 8,
        normalize: bool = True
    ) -> Tuple['SFCWDataset', 'SFCWDataset', 'SFCWDataset']:
        """
        Load data and return train, val, test datasets with MODEL-LEVEL split.

        Each split contains completely different models/scenes.
        No data leakage between splits.

        IMPORTANT: Scale factor is computed from training set and applied to
        val/test sets to ensure consistent normalization.

        Args:
            data_path: Path to dataset directory
            model_range: Tuple (start, end) for model range
            configs: List of configurations to use
            train_ratio: Ratio of models for training
            val_ratio: Ratio of models for validation
            seed: Random seed for reproducible splitting
            num_workers: Number of workers for parallel loading
            normalize: Whether to normalize data (recommended)

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset)
        """
        logger.info("=" * 60)
        logger.info("Loading datasets with MODEL-LEVEL split")
        logger.info(f"Normalization: {normalize}")
        logger.info("=" * 60)
        
        common_args = {
            'data_path': data_path,
            'model_range': model_range,
            'configs': configs,
            'train_ratio': train_ratio,
            'val_ratio': val_ratio,
            'seed': seed,
            'num_workers': num_workers,
            'normalize': normalize
        }

        # Load train first to compute scale factor
        train_dataset = cls(split='train', scale_factor=None, **common_args)

        # Use train's scale factor for val and test
        scale_factor = train_dataset.scale_factor

        val_dataset = cls(split='val', scale_factor=scale_factor, **common_args)
        test_dataset = cls(split='test', scale_factor=scale_factor, **common_args)
        
        logger.info("=" * 60)
        logger.info("Dataset loading complete!")
        logger.info(f"  Normalization: {normalize}")
        logger.info(f"  Scale factor: {scale_factor:.6e}")
        logger.info(f"  Train: {len(train_dataset):,} samples ({len(train_dataset.train_models)} models)")
        logger.info(f"  Val:   {len(val_dataset):,} samples ({len(val_dataset.val_models)} models)")
        logger.info(f"  Test:  {len(test_dataset):,} samples ({len(test_dataset.test_models)} models)")
        logger.info("=" * 60)
        
        return train_dataset, val_dataset, test_dataset