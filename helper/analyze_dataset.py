#!/usr/bin/env python3
"""
SFCW Dataset Analysis and Validation Script

This script helps analyze the SFCW radar dataset structure and validate
that all expected files are present and accessible.

Updated for the correct data structure:
- data_1e+05.h5: Noisy input signals
- data_1e+07.h5: Clean target signals  
- data_1e+06.h5: Skipped
"""

import os
import h5py
import numpy as np
from pathlib import Path

def analyze_dataset_structure(dataset_path, max_models=None, verbose=True):
    """
    Analyze the complete dataset structure and report on file availability.
    
    Args:
        dataset_path: Path to the dataset directory
        max_models: Maximum number of models to check (None for all)
        verbose: Print detailed information
    
    Returns:
        Dictionary with analysis results
    """
    
    dataset_path = Path(dataset_path)
    
    if not dataset_path.exists():
        raise ValueError(f"Dataset path does not exist: {dataset_path}")
    
    configs = ['original', 'aug1', 'aug2', 'aug3', 'aug4']
    # Only check noisy and clean files (skip data_1e+06.h5)
    noisy_file = 'data_1e+05.h5'  # Noisy input
    clean_file = 'data_1e+07.h5'  # Clean target
    
    analysis = {
        'total_expected_pairs': 0,
        'total_found_pairs': 0,
        'missing_noisy_files': [],
        'missing_clean_files': [],
        'complete_pairs': [],
        'model_stats': {},
        'config_stats': {config: {'complete_pairs': 0, 'missing_pairs': 0} for config in configs},
        'file_sizes': [],
        'data_shapes': []
    }
    
    # Find all model directories
    model_dirs = [d for d in dataset_path.iterdir() if d.is_dir() and d.name.startswith('model_')]
    model_numbers = [int(d.name.split('_')[1]) for d in model_dirs]
    
    if max_models:
        model_numbers = [n for n in model_numbers if n <= max_models]
        
    model_numbers.sort()
    
    if verbose:
        print(f"Analyzing dataset at: {dataset_path}")
        print(f"Found model directories: {len(model_numbers)}")
        print(f"Model range: {min(model_numbers) if model_numbers else 'None'} - {max(model_numbers) if model_numbers else 'None'}")
        print(f"Configurations: {configs}")
        print(f"Noisy input file: {noisy_file}")
        print(f"Clean target file: {clean_file}")
        print("\nScanning file pairs...")
    
    for model_num in model_numbers:
        model_name = f"model_{model_num:03d}"
        model_path = dataset_path / model_name
        
        model_stats = {
            'complete_pairs': 0,
            'missing_pairs': 0,
            'configs': {config: {'complete_pairs': 0, 'missing_pairs': 0} for config in configs}
        }
        
        for config in configs:
            config_path = model_path / config
            
            # Check for both noisy and clean files
            noisy_path = config_path / noisy_file
            clean_path = config_path / clean_file
            
            analysis['total_expected_pairs'] += 1
            
            # Check if both files exist
            noisy_exists = noisy_path.exists()
            clean_exists = clean_path.exists()
            
            if noisy_exists and clean_exists:
                # Both files exist - complete pair
                analysis['total_found_pairs'] += 1
                model_stats['complete_pairs'] += 1
                model_stats['configs'][config]['complete_pairs'] += 1
                analysis['config_stats'][config]['complete_pairs'] += 1
                analysis['complete_pairs'].append(str(config_path))
                
                # Get file sizes
                noisy_size = noisy_path.stat().st_size
                clean_size = clean_path.stat().st_size
                analysis['file_sizes'].extend([noisy_size, clean_size])
                
                # Try to read data shapes
                try:
                    with h5py.File(noisy_path, 'r') as f:
                        if 'raw_signal' in f:
                            shape = f['raw_signal'].shape
                            analysis['data_shapes'].append(('noisy', shape))
                    with h5py.File(clean_path, 'r') as f:
                        if 'raw_signal' in f:
                            shape = f['raw_signal'].shape
                            analysis['data_shapes'].append(('clean', shape))
                except Exception as e:
                    if verbose:
                        print(f"Warning: Could not read {config_path}: {e}")
            else:
                # Missing files
                model_stats['missing_pairs'] += 1
                model_stats['configs'][config]['missing_pairs'] += 1
                analysis['config_stats'][config]['missing_pairs'] += 1
                
                if not noisy_exists:
                    analysis['missing_noisy_files'].append(str(noisy_path))
                if not clean_exists:
                    analysis['missing_clean_files'].append(str(clean_path))
                    
        analysis['model_stats'][model_name] = model_stats
        
        if verbose and model_num % 50 == 0:
            print(f"Processed {model_num}/{max(model_numbers)} models...")
    
    # Calculate statistics
    if analysis['file_sizes']:
        analysis['avg_file_size_mb'] = np.mean(analysis['file_sizes']) / (1024 * 1024)
        analysis['total_size_gb'] = sum(analysis['file_sizes']) / (1024 * 1024 * 1024)
    
    analysis['completion_rate'] = analysis['total_found_pairs'] / analysis['total_expected_pairs'] if analysis['total_expected_pairs'] > 0 else 0
    
    return analysis

def print_analysis_report(analysis, top_missing=10):
    """Print a comprehensive analysis report."""
    
    print("\n" + "="*80)
    print("SFCW DATASET ANALYSIS REPORT")
    print("="*80)
    
    # Overall statistics
    print(f"\nOVERALL STATISTICS:")
    print(f"  Total expected file pairs: {analysis['total_expected_pairs']:,}")
    print(f"  Total complete pairs: {analysis['total_found_pairs']:,}")
    print(f"  Missing noisy files: {len(analysis['missing_noisy_files']):,}")
    print(f"  Missing clean files: {len(analysis['missing_clean_files']):,}")
    print(f"  Completion rate: {analysis['completion_rate']*100:.2f}%")
    
    if analysis.get('avg_file_size_mb'):
        print(f"  Average file size: {analysis['avg_file_size_mb']:.2f} MB")
        print(f"  Total dataset size: {analysis['total_size_gb']:.2f} GB")
    
    # Configuration statistics
    print(f"\nCONFIGURATION STATISTICS:")
    for config, stats in analysis['config_stats'].items():
        total = stats['complete_pairs'] + stats['missing_pairs']
        rate = stats['complete_pairs'] / total * 100 if total > 0 else 0
        print(f"  {config:10s}: {stats['complete_pairs']:6,}/{total:6,} pairs ({rate:6.2f}%)")
    
    # Data shape statistics
    if analysis['data_shapes']:
        noisy_shapes = [shape for file_type, shape in analysis['data_shapes'] if file_type == 'noisy']
        clean_shapes = [shape for file_type, shape in analysis['data_shapes'] if file_type == 'clean']
        
        print(f"\nDATA SHAPE STATISTICS:")
        if noisy_shapes:
            unique_noisy = np.unique(np.array(noisy_shapes), axis=0)
            print(f"  Noisy file shapes: {len(unique_noisy)} unique")
            for shape in unique_noisy:
                count = sum(1 for s in noisy_shapes if tuple(s) == tuple(shape))
                print(f"    {tuple(shape)}: {count:,} files")
                
        if clean_shapes:
            unique_clean = np.unique(np.array(clean_shapes), axis=0)
            print(f"  Clean file shapes: {len(unique_clean)} unique")
            for shape in unique_clean:
                count = sum(1 for s in clean_shapes if tuple(s) == tuple(shape))
                print(f"    {tuple(shape)}: {count:,} files")
    
    # Missing files
    total_missing = len(analysis['missing_noisy_files']) + len(analysis['missing_clean_files'])
    if total_missing > 0:
        print(f"\nMISSING FILES (showing first {top_missing} of each type):")
        
        if analysis['missing_noisy_files']:
            print(f"  Missing noisy files ({len(analysis['missing_noisy_files'])}):")
            for i, missing_file in enumerate(analysis['missing_noisy_files'][:top_missing]):
                print(f"    {i+1:3d}. {missing_file}")
            if len(analysis['missing_noisy_files']) > top_missing:
                print(f"    ... and {len(analysis['missing_noisy_files']) - top_missing} more")
                
        if analysis['missing_clean_files']:
            print(f"  Missing clean files ({len(analysis['missing_clean_files'])}):")
            for i, missing_file in enumerate(analysis['missing_clean_files'][:top_missing]):
                print(f"    {i+1:3d}. {missing_file}")
            if len(analysis['missing_clean_files']) > top_missing:
                print(f"    ... and {len(analysis['missing_clean_files']) - top_missing} more")
    
    # Model statistics summary
    model_completion_rates = []
    for model_name, stats in analysis['model_stats'].items():
        total = stats['complete_pairs'] + stats['missing_pairs']
        if total > 0:
            rate = stats['complete_pairs'] / total
            model_completion_rates.append(rate)
    
    if model_completion_rates:
        rates = np.array(model_completion_rates)
        print(f"\nMODEL COMPLETION STATISTICS:")
        print(f"  Complete models (100%): {np.sum(rates == 1.0):,}")
        print(f"  Partial models: {np.sum((rates > 0) & (rates < 1.0)):,}")
        print(f"  Empty models (0%): {np.sum(rates == 0):,}")
        print(f"  Average completion: {np.mean(rates)*100:.2f}%")

def validate_data_loading(dataset_path, test_files=5, verbose=True):
    """Test loading a few files to ensure they work with the dataset class."""
    
    print("\n" + "="*60)
    print("DATA LOADING VALIDATION")
    print("="*60)
    
    # Import the dataset class
    import sys
    import torch
    sys.path.append('.')
    from SFCW import SFCWDataset
    
    try:
        # Test with a small subset
        print("Testing dataset loading with small subset...")
        dataset = SFCWDataset(
            data_path=dataset_path,
            model_range=(1, 3),  # Just first 3 models
            configs=['original'],  # Just original config
            split='train'
        )
        
        print(f"✓ Dataset created successfully")
        print(f"✓ Dataset size: {len(dataset):,} samples")
        
        # Test loading a few samples
        print(f"\nTesting sample loading...")
        for i in range(min(test_files, len(dataset))):
            noisy, clean = dataset[i]
            print(f"  Sample {i}: noisy={noisy.shape}, clean={clean.shape}, dtype={noisy.dtype}")
            
            # Basic validation
            assert noisy.shape == (2, 128), f"Unexpected noisy shape: {noisy.shape}"
            assert clean.shape == (2, 128), f"Unexpected clean shape: {clean.shape}"
            assert noisy.dtype == torch.float32, f"Unexpected dtype: {noisy.dtype}"
            
        print(f"✓ All sample loading tests passed")
        
        # Test dataset info
        info = dataset.get_dataset_info()
        print(f"\nDataset info:")
        for key, value in info.items():
            print(f"  {key}: {value}")
            
        print(f"\n✅ All validation tests PASSED")
        return True
        
    except Exception as e:
        print(f"\n❌ Validation FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze SFCW dataset structure")
    parser.add_argument('--dataset_path', type=str, 
                       default='/mnt/home/taha.hussain@ad.five-d.ai/Dataset/data/dataset',
                       help='Path to dataset directory')
    parser.add_argument('--max_models', type=int, default=None,
                       help='Maximum number of models to analyze (for testing)')
    parser.add_argument('--validate', action='store_true',
                       help='Run data loading validation tests')
    parser.add_argument('--quick', action='store_true',
                       help='Quick analysis (max 10 models)')
    
    args = parser.parse_args()
    
    if args.quick:
        args.max_models = 10
    
    try:
        # Run analysis
        analysis = analyze_dataset_structure(args.dataset_path, args.max_models)
        print_analysis_report(analysis)
        
        # Run validation if requested
        if args.validate:
            validate_data_loading(args.dataset_path)
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())