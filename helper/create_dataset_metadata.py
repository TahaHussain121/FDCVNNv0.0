#!/usr/bin/env python3
"""
Script to create dataset metadata JSON file for faster SFCW dataset loading.

This script scans the dataset directory and creates a comprehensive JSON file
containing all file paths, shapes, and metadata. This allows the training
pipeline to load data much faster by avoiding repeated file system operations.
"""

import os
import h5py
import json
import argparse
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any
import numpy as np

def setup_logging():
    """Setup logging for metadata creation."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def scan_dataset(data_path: str, 
                model_range: tuple = (1, 1400), 
                configs: List[str] = None) -> Dict[str, Any]:
    """
    Scan dataset directory and create comprehensive metadata.
    
    Args:
        data_path: Path to dataset directory
        model_range: Tuple (start, end) for model range
        configs: List of configurations to scan
        
    Returns:
        Dictionary containing all metadata
    """
    logger = logging.getLogger(__name__)
    
    if configs is None:
        configs = ['original', 'aug1', 'aug2', 'aug3', 'aug4']
    
    # Fixed file names
    noisy_file = 'data_1e+05.h5'
    clean_file = 'data_1e+07.h5'
    
    metadata = {
        "created_at": datetime.now().isoformat(),
        "data_path": data_path,
        "scan_parameters": {
            "model_range": list(model_range),
            "configs": configs,
            "noisy_file": noisy_file,
            "clean_file": clean_file
        },
        "file_pairs": [],
        "stats": {
            "total_models_found": 0,
            "total_configs_found": set(),
            "total_file_pairs": 0,
            "total_samples": 0,
            "total_size_bytes": 0,
            "models_with_missing_files": [],
            "configs_per_model": {}
        }
    }
    
    logger.info(f"Scanning dataset: {data_path}")
    logger.info(f"Model range: {model_range[0]}-{model_range[1]}")
    logger.info(f"Configurations: {configs}")
    
    models_found = set()
    
    # Scan all model directories
    for model_id in range(model_range[0], model_range[1] + 1):
        model_name = f"model_{model_id:03d}"
        model_dir = os.path.join(data_path, model_name)
        
        if not os.path.exists(model_dir):
            continue
            
        model_configs_found = []
        
        # Scan all configurations for this model
        for config in configs:
            config_dir = os.path.join(model_dir, config)
            
            if not os.path.exists(config_dir):
                continue
                
            noisy_path = os.path.join(config_dir, noisy_file)
            clean_path = os.path.join(config_dir, clean_file)
            
            # Check if both files exist
            if not (os.path.exists(noisy_path) and os.path.exists(clean_path)):
                logger.warning(f"Missing files in {model_name}/{config}")
                continue
            
            try:
                # Get file information without loading full data
                with h5py.File(noisy_path, 'r') as f:
                    raw_shape = f['raw_signal'].shape  # (B, Tx, Rx, 1, 128)
                    noisy_dtype = str(f['raw_signal'].dtype)
                
                with h5py.File(clean_path, 'r') as f:
                    clean_shape = f['raw_signal'].shape
                    clean_dtype = str(f['raw_signal'].dtype)
                
                # Verify shapes match
                if raw_shape != clean_shape:
                    logger.error(f"Shape mismatch in {model_name}/{config}: {raw_shape} vs {clean_shape}")
                    continue
                
                # Calculate number of samples (B * Tx * Rx)
                num_samples = raw_shape[0] * raw_shape[1] * raw_shape[2]
                
                # Get file sizes
                noisy_size = os.path.getsize(noisy_path)
                clean_size = os.path.getsize(clean_path)
                total_size = noisy_size + clean_size
                
                file_pair = {
                    "model_id": model_id,
                    "model_name": model_name,
                    "config": config,
                    "noisy_path": noisy_path,
                    "clean_path": clean_path,
                    "raw_shape": list(raw_shape),  # [B, Tx, Rx, 1, freq_bins]
                    "flattened_samples": num_samples,  # B * Tx * Rx
                    "freq_bins": raw_shape[-1],  # Usually 128
                    "noisy_dtype": noisy_dtype,
                    "clean_dtype": clean_dtype,
                    "file_sizes": {
                        "noisy_bytes": noisy_size,
                        "clean_bytes": clean_size,
                        "total_bytes": total_size
                    }
                }
                
                metadata["file_pairs"].append(file_pair)
                metadata["stats"]["total_samples"] += num_samples
                metadata["stats"]["total_size_bytes"] += total_size
                metadata["stats"]["total_configs_found"].add(config)
                
                model_configs_found.append(config)
                
                if len(metadata["file_pairs"]) % 50 == 0:
                    logger.info(f"Processed {len(metadata['file_pairs'])} file pairs...")
                
            except Exception as e:
                logger.error(f"Error processing {model_name}/{config}: {e}")
                continue
        
        if model_configs_found:
            models_found.add(model_id)
            metadata["stats"]["configs_per_model"][model_name] = model_configs_found
        else:
            metadata["stats"]["models_with_missing_files"].append(model_name)
    
    # Finalize statistics
    metadata["stats"]["total_models_found"] = len(models_found)
    metadata["stats"]["total_configs_found"] = list(metadata["stats"]["total_configs_found"])
    metadata["stats"]["total_file_pairs"] = len(metadata["file_pairs"])
    metadata["stats"]["total_size_gb"] = metadata["stats"]["total_size_bytes"] / (1024**3)
    
    logger.info("=" * 60)
    logger.info("DATASET SCAN COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Models found: {len(models_found)} (range: {min(models_found) if models_found else 'N/A'}-{max(models_found) if models_found else 'N/A'})")
    logger.info(f"Configurations found: {metadata['stats']['total_configs_found']}")
    logger.info(f"Total file pairs: {metadata['stats']['total_file_pairs']}")
    logger.info(f"Total samples: {metadata['stats']['total_samples']:,}")
    logger.info(f"Total size: {metadata['stats']['total_size_gb']:.2f} GB")
    logger.info(f"Models with missing files: {len(metadata['stats']['models_with_missing_files'])}")
    logger.info("=" * 60)
    
    return metadata

def save_metadata(metadata: Dict[str, Any], output_path: str) -> None:
    """Save metadata to JSON file."""
    logger = logging.getLogger(__name__)
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # Save with pretty formatting
    with open(output_path, 'w') as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    
    logger.info(f"Metadata saved to: {output_path}")
    
    # Also create a summary file
    summary_path = output_path.replace('.json', '_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("SFCW Dataset Metadata Summary\n")
        f.write("=" * 50 + "\n")
        f.write(f"Created: {metadata['created_at']}\n")
        f.write(f"Dataset path: {metadata['data_path']}\n")
        f.write(f"Model range: {metadata['scan_parameters']['model_range']}\n")
        f.write(f"Configurations: {metadata['scan_parameters']['configs']}\n\n")
        
        f.write("Statistics:\n")
        f.write("-" * 20 + "\n")
        f.write(f"Models found: {metadata['stats']['total_models_found']}\n")
        f.write(f"File pairs: {metadata['stats']['total_file_pairs']}\n")
        f.write(f"Total samples: {metadata['stats']['total_samples']:,}\n")
        f.write(f"Total size: {metadata['stats']['total_size_gb']:.2f} GB\n")
        f.write(f"Configurations found: {metadata['stats']['total_configs_found']}\n")
        
        if metadata['stats']['models_with_missing_files']:
            f.write(f"\nModels with missing files: {len(metadata['stats']['models_with_missing_files'])}\n")
            for model in metadata['stats']['models_with_missing_files'][:10]:  # Show first 10
                f.write(f"  - {model}\n")
            if len(metadata['stats']['models_with_missing_files']) > 10:
                f.write(f"  ... and {len(metadata['stats']['models_with_missing_files']) - 10} more\n")
    
    logger.info(f"Summary saved to: {summary_path}")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Create SFCW dataset metadata JSON file',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--data-path', type=str, required=True,
                       help='Path to SFCW dataset directory')
    parser.add_argument('--output', '-o', type=str, default='dataset_metadata.json',
                       help='Output JSON file path')
    parser.add_argument('--model-start', type=int, default=1,
                       help='Start model number')
    parser.add_argument('--model-end', type=int, default=1400,
                       help='End model number')
    parser.add_argument('--configs', nargs='+', 
                       default=['original', 'aug1', 'aug2', 'aug3', 'aug4'],
                       help='Configurations to scan')
    parser.add_argument('--subset', type=int, default=None,
                       help='Only scan first N models (for testing)')
    
    return parser.parse_args()

def main():
    """Main function."""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    args = parse_arguments()
    
    # Adjust model range if subset requested
    model_end = args.model_end
    if args.subset:
        model_end = min(args.model_start + args.subset - 1, args.model_end)
        logger.info(f"Subset mode: scanning only first {args.subset} models")
    
    model_range = (args.model_start, model_end)
    
    logger.info("Starting dataset metadata creation")
    logger.info(f"Dataset path: {args.data_path}")
    logger.info(f"Output file: {args.output}")
    logger.info(f"Model range: {model_range}")
    logger.info(f"Configurations: {args.configs}")
    
    try:
        # Scan dataset
        metadata = scan_dataset(
            data_path=args.data_path,
            model_range=model_range,
            configs=args.configs
        )
        
        # Save metadata
        save_metadata(metadata, args.output)
        
        logger.info("Metadata creation completed successfully!")
        logger.info(f"Use this metadata file in your training with: --metadata-file {args.output}")
        
    except Exception as e:
        logger.error(f"Error creating metadata: {e}")
        raise

if __name__ == '__main__':
    main()