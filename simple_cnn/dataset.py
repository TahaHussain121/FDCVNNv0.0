"""
Dataset loader for magnitude-only SFCW radar data.
Extracts only magnitude information from complex signals.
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


class MagnitudeDataset(Dataset):
    """
    Dataset for magnitude-only SFCW radar data from HDF5 files.
    
    Loads complex frequency domain data and extracts only magnitude components
    for denoising tasks. Discards phase information completely.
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
        Initialize the magnitude-only SFCW dataset.

        Args:
            data_path: Path to dataset directory
            model_range: Tuple (start, end) for model range. If None, uses (1, 1400)
            configs: List of configurations. If None, uses all
            split: 'train', 'val', or 'test'
            train_ratio: Ratio of models for training
            val_ratio: Ratio of models for validation
            seed: Random seed for reproducible splitting
            num_workers: Number of workers for parallel loading
            normalize: Whether to normalize data to [0, 1] range
            scale_factor: Pre-computed scale factor (use train's scale for val/test)
        """
        logger.info(f"Initializing MagnitudeDataset (split={split}, normalize={normalize})")
        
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
        
        # Initialize data containers
        self.samples = []
        self.data_stats = None
        
        # Load and prepare data
        self._load_data()
        self._prepare_split()
        
        logger.info(f"Dataset initialized: {len(self.samples)} samples")
    
    def _load_data(self) -> None:
        """Load all relevant HDF5 files in parallel and extract magnitude data."""
        logger.info("Loading HDF5 files for magnitude extraction...")
        
        # Find all relevant files
        file_pairs = self._find_file_pairs()
        logger.info(f"Found {len(file_pairs)} file pairs to load")
        
        # Load files in parallel
        all_samples = []
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_to_info = {
                executor.submit(self._load_magnitude_from_file_pair, noisy_file, clean_file, model_id, config): 
                (model_id, config) for noisy_file, clean_file, model_id, config in file_pairs
            }
            
            for future in as_completed(future_to_info):
                model_id, config = future_to_info[future]
                try:
                    samples = future.result()
                    all_samples.extend(samples)
                    if len(samples) > 0:
                        logger.debug(f"Loaded {len(samples)} magnitude samples from model {model_id}, config {config}")
                except Exception as exc:
                    logger.warning(f"Failed to load model {model_id}, config {config}: {exc}")
        
        self.samples = all_samples
        logger.info(f"Total magnitude samples loaded: {len(self.samples)}")
        
        # Compute normalization statistics if needed
        if self.normalize and self.scale_factor is None:
            self._compute_normalization_stats()
    
    def _find_file_pairs(self) -> List[Tuple[str, str, int, str]]:
        """Find all (noisy, clean, model_id, config) file pairs."""
        file_pairs = []
        
        for model_id in range(self.model_range[0], self.model_range[1] + 1):
            model_dir = os.path.join(self.data_path, f"model_{model_id}")
            if not os.path.exists(model_dir):
                continue
                
            for config in self.configs:
                config_dir = os.path.join(model_dir, config)
                if not os.path.exists(config_dir):
                    continue
                
                # Look for noisy and clean files
                noisy_file = os.path.join(config_dir, "data_1e+05.h5")
                clean_file = os.path.join(config_dir, "data_1e+07.h5")
                
                if os.path.exists(noisy_file) and os.path.exists(clean_file):
                    file_pairs.append((noisy_file, clean_file, model_id, config))
        
        return file_pairs
    
    def _load_magnitude_from_file_pair(self, noisy_file: str, clean_file: str, 
                                     model_id: int, config: str) -> List[Dict[str, Any]]:
        """Load magnitude data from a noisy/clean file pair."""
        samples = []
        
        try:
            with h5py.File(noisy_file, 'r') as noisy_h5, h5py.File(clean_file, 'r') as clean_h5:
                # Get all measurement keys
                noisy_keys = list(noisy_h5.keys())
                clean_keys = list(clean_h5.keys())
                
                # Find common keys
                common_keys = set(noisy_keys) & set(clean_keys)
                
                for key in common_keys:
                    # Load complex data
                    noisy_complex = noisy_h5[key][:]  # Shape: (128,) complex
                    clean_complex = clean_h5[key][:]  # Shape: (128,) complex
                    
                    # Extract magnitude only
                    noisy_magnitude = np.abs(noisy_complex)  # Shape: (128,)
                    clean_magnitude = np.abs(clean_complex)  # Shape: (128,)
                    
                    # Convert to tensors and add channel dimension
                    noisy_magnitude = torch.from_numpy(noisy_magnitude).float().unsqueeze(0)  # (1, 128)
                    clean_magnitude = torch.from_numpy(clean_magnitude).float().unsqueeze(0)  # (1, 128)
                    
                    samples.append({
                        'noisy': noisy_magnitude,
                        'clean': clean_magnitude,
                        'model_id': model_id,
                        'config': config,
                        'measurement_key': key
                    })
        
        except Exception as e:
            logger.error(f"Error loading magnitude data from {noisy_file}: {e}")
        
        return samples
    
    def _compute_normalization_stats(self) -> None:
        """Compute normalization statistics for magnitude data."""
        logger.info("Computing magnitude normalization statistics...")
        
        all_magnitudes = []
        for sample in self.samples:
            all_magnitudes.append(sample['noisy'])
            all_magnitudes.append(sample['clean'])
        
        # Stack all magnitude data
        magnitude_tensor = torch.stack(all_magnitudes, dim=0)  # (N, 1, 128)
        
        # Compute max for normalization to [0, 1]
        self.scale_factor = magnitude_tensor.max().item()
        
        logger.info(f"Magnitude normalization scale factor: {self.scale_factor}")
        
        # Store stats for potential analysis
        self.data_stats = {
            'magnitude_max': self.scale_factor,
            'magnitude_min': magnitude_tensor.min().item(),
            'magnitude_mean': magnitude_tensor.mean().item(),
            'magnitude_std': magnitude_tensor.std().item(),
            'num_samples': len(all_magnitudes) // 2  # Divide by 2 since we counted both noisy and clean
        }
    
    def _prepare_split(self) -> None:
        """Prepare train/val/test split based on model IDs."""
        # Group samples by model_id
        model_samples = {}
        for sample in self.samples:
            model_id = sample['model_id']
            if model_id not in model_samples:
                model_samples[model_id] = []
            model_samples[model_id].append(sample)
        
        # Get unique model IDs and sort them
        model_ids = sorted(model_samples.keys())
        
        # Set random seed for reproducible splitting
        rng = np.random.default_rng(self.seed)
        rng.shuffle(model_ids)
        
        # Split model IDs
        n_models = len(model_ids)
        n_train = int(n_models * self.train_ratio)
        n_val = int(n_models * self.val_ratio)
        
        train_model_ids = set(model_ids[:n_train])
        val_model_ids = set(model_ids[n_train:n_train + n_val])
        test_model_ids = set(model_ids[n_train + n_val:])
        
        # Select samples based on split
        if self.split == 'train':
            target_model_ids = train_model_ids
        elif self.split == 'val':
            target_model_ids = val_model_ids
        else:  # test
            target_model_ids = test_model_ids
        
        # Filter samples
        filtered_samples = []
        for sample in self.samples:
            if sample['model_id'] in target_model_ids:
                filtered_samples.append(sample)
        
        self.samples = filtered_samples
        
        logger.info(f"Split '{self.split}': {len(target_model_ids)} models, {len(self.samples)} samples")
        logger.info(f"Model ID range for {self.split}: {min(target_model_ids) if target_model_ids else 'None'} - {max(target_model_ids) if target_model_ids else 'None'}")
    
    def get_normalization_stats(self) -> Dict[str, float]:
        """Get normalization statistics."""
        if self.data_stats is None:
            return {}
        return self.data_stats.copy()
    
    def get_scale_factor(self) -> Optional[float]:
        """Get the scale factor for normalization."""
        return self.scale_factor
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Tuple of (noisy_magnitude, clean_magnitude) tensors, both shape (1, 128)
        """
        sample = self.samples[idx]
        
        noisy = sample['noisy']  # (1, 128)
        clean = sample['clean']  # (1, 128)
        
        # Apply normalization if enabled
        if self.normalize and self.scale_factor is not None:
            noisy = noisy / self.scale_factor
            clean = clean / self.scale_factor
        
        return noisy, clean