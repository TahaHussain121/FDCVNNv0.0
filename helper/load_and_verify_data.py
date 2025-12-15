#!/usr/bin/env python3
"""
Script to load and verify radar simulation data.
Supports all output formats: HDF5 (.h5), MATLAB (.mat), and NumPy (.npy)
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Optional, List
import numpy as np
import matplotlib.pyplot as plt

# Try to import optional dependencies
try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False
    print("Warning: h5py not installed. Cannot load .h5 files")

try:
    import scipy.io as sio
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not installed. Cannot load .mat files")


class RadarDataLoader:
    """Load and verify radar simulation data from various formats."""

    def __init__(self, dataset_dir: str):
        """
        Initialize the data loader.

        Args:
            dataset_dir: Path to the dataset directory containing model_XXX folders
        """
        self.dataset_dir = Path(dataset_dir)
        if not self.dataset_dir.exists():
            raise ValueError(f"Dataset directory not found: {dataset_dir}")

    def list_models(self) -> List[str]:
        """List all available models in the dataset."""
        models = []
        for item in sorted(self.dataset_dir.iterdir()):
            if item.is_dir() and item.name.startswith('model_'):
                models.append(item.name)
        return models

    def list_configurations(self, model_id: str) -> List[str]:
        """List all configurations for a given model."""
        model_path = self.dataset_dir / model_id
        if not model_path.exists():
            raise ValueError(f"Model not found: {model_id}")

        configs = []
        for item in sorted(model_path.iterdir()):
            if item.is_dir():
                configs.append(item.name)
        return configs

    def load_metadata(self, model_id: str, config: str = "original") -> Optional[Dict]:
        """Load metadata JSON file."""
        # Metadata is at model level, not config level
        meta_path = self.dataset_dir / model_id / "simulation_summary.json"
        if not meta_path.exists():
            print(f"Warning: No metadata found at {meta_path}")
            return None

        with open(meta_path, 'r') as f:
            return json.load(f)

    def load_h5_data(self, model_id: str, config: str = "original",
                     sample_count: Optional[str] = None) -> Dict:
        """
        Load data from HDF5 file.

        Args:
            model_id: Model ID (e.g., 'model_001')
            config: Configuration name (e.g., 'original', 'augmentation1')
            sample_count: Sample count suffix (e.g., '1e6'), None for no suffix

        Returns:
            Dictionary containing all data fields
        """
        if not HAS_H5PY:
            raise ImportError("h5py is required to load .h5 files")

        # Build filename
        if sample_count:
            # Convert scientific notation to match file format (e.g., 1e6 -> 1e+06)
            try:
                val = float(sample_count)
                formatted_count = f"{val:.0e}".replace('e+0', 'e+').replace('e-0', 'e-')
                # Ensure we have at least 2 digits in exponent
                if 'e+' in formatted_count and len(formatted_count.split('e+')[1]) == 1:
                    parts = formatted_count.split('e+')
                    formatted_count = f"{parts[0]}e+0{parts[1]}"
                elif 'e-' in formatted_count and len(formatted_count.split('e-')[1]) == 1:
                    parts = formatted_count.split('e-')
                    formatted_count = f"{parts[0]}e-0{parts[1]}"
                suffix = f"_{formatted_count}"
            except ValueError:
                # If conversion fails, use the original format
                suffix = f"_{sample_count}"
        else:
            suffix = ""
        filename = f"data{suffix}.h5"
        file_path = self.dataset_dir / model_id / config / filename

        if not file_path.exists():
            raise FileNotFoundError(f"HDF5 file not found: {file_path}")

        print(f"Loading HDF5: {file_path}")

        data = {}
        with h5py.File(file_path, 'r') as f:
            # Load main datasets
            data['raw_signal'] = f['raw_signal'][:]
            data['reconstruction_db'] = f['reconstruction_db'][:]
            data['Tx'] = f['Tx'][:]
            data['Rx'] = f['Rx'][:]
            data['freq'] = f['freq'][:]
            data['aabb_min'] = f['aabb_min'][:]
            data['aabb_max'] = f['aabb_max'][:]

            # Load config attributes
            if 'config' in f:
                config_grp = f['config']
                data['config'] = {}

                # Get attributes
                for key, value in config_grp.attrs.items():
                    data['config'][key] = value

                # Get datasets
                for key in config_grp.keys():
                    data['config'][key] = config_grp[key][:]

            # Load alignment info
            if 'alignment_info' in f:
                align_grp = f['alignment_info']
                data['alignment_info'] = {}

                # Get attributes
                for key, value in align_grp.attrs.items():
                    data['alignment_info'][key] = value

                # Get datasets
                for key in align_grp.keys():
                    data['alignment_info'][key] = align_grp[key][:]

        return data

    def load_mat_data(self, model_id: str, config: str = "original",
                      sample_count: Optional[str] = None) -> Dict:
        """Load data from MATLAB file."""
        if not HAS_SCIPY:
            raise ImportError("scipy is required to load .mat files")

        # Build filename
        if sample_count:
            # Convert scientific notation to match file format (e.g., 1e6 -> 1e+06)
            try:
                val = float(sample_count)
                formatted_count = f"{val:.0e}".replace('e+0', 'e+').replace('e-0', 'e-')
                # Ensure we have at least 2 digits in exponent
                if 'e+' in formatted_count and len(formatted_count.split('e+')[1]) == 1:
                    parts = formatted_count.split('e+')
                    formatted_count = f"{parts[0]}e+0{parts[1]}"
                elif 'e-' in formatted_count and len(formatted_count.split('e-')[1]) == 1:
                    parts = formatted_count.split('e-')
                    formatted_count = f"{parts[0]}e-0{parts[1]}"
                suffix = f"_{formatted_count}"
            except ValueError:
                # If conversion fails, use the original format
                suffix = f"_{sample_count}"
        else:
            suffix = ""
        filename = f"data{suffix}.mat"
        file_path = self.dataset_dir / model_id / config / filename

        if not file_path.exists():
            raise FileNotFoundError(f"MAT file not found: {file_path}")

        print(f"Loading MAT: {file_path}")

        return sio.loadmat(str(file_path))

    def load_npy_data(self, model_id: str, config: str = "original",
                      sample_count: Optional[str] = None) -> Dict:
        """Load data from NumPy files."""
        # Build filenames
        if sample_count:
            # Convert scientific notation to match file format (e.g., 1e6 -> 1e+06)
            try:
                val = float(sample_count)
                formatted_count = f"{val:.0e}".replace('e+0', 'e+').replace('e-0', 'e-')
                # Ensure we have at least 2 digits in exponent
                if 'e+' in formatted_count and len(formatted_count.split('e+')[1]) == 1:
                    parts = formatted_count.split('e+')
                    formatted_count = f"{parts[0]}e+0{parts[1]}"
                elif 'e-' in formatted_count and len(formatted_count.split('e-')[1]) == 1:
                    parts = formatted_count.split('e-')
                    formatted_count = f"{parts[0]}e-0{parts[1]}"
                suffix = f"_{formatted_count}"
            except ValueError:
                # If conversion fails, use the original format
                suffix = f"_{sample_count}"
        else:
            suffix = ""
        raw_filename = f"raw{suffix}.npy"
        heatmap_filename = f"heatmap{suffix}.npy"

        raw_path = self.dataset_dir / model_id / config / raw_filename
        heatmap_path = self.dataset_dir / model_id / config / heatmap_filename

        if not raw_path.exists():
            raise FileNotFoundError(f"NPY file not found: {raw_path}")
        if not heatmap_path.exists():
            raise FileNotFoundError(f"NPY file not found: {heatmap_path}")

        print(f"Loading NPY: {raw_path} and {heatmap_path}")

        return {
            'raw_signal': np.load(str(raw_path)),
            'reconstruction_db': np.load(str(heatmap_path))
        }

    def visualize_reconstruction(self, data: Dict, model_id: str, config: str,
                                 sample_count: Optional[str] = None,
                                 threshold_db: float = -25):
        """Visualize the radar reconstruction."""
        reconstruction_db = data['reconstruction_db']

        # Try to get bounds from data
        if 'aabb_min' in data and 'aabb_max' in data:
            aabb_min = data['aabb_min']
            aabb_max = data['aabb_max']
        else:
            # Default bounds if not available
            aabb_min = np.array([0, 0, 0])
            aabb_max = np.array([1, 1, 1])

        plt.figure(figsize=(12, 9))

        # Main reconstruction
        plt.subplot(2, 2, 1)
        plt.imshow(
            reconstruction_db[..., ::-1].T,
            vmin=threshold_db,
            vmax=0,
            cmap='jet',
            extent=[aabb_min[0], aabb_max[0], aabb_min[1], aabb_max[1]],
            aspect='auto',
            origin='lower'
        )
        plt.colorbar(label='Intensity (dB)')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        title = f'{model_id}/{config}'
        if sample_count:
            title += f' ({sample_count} samples)'
        plt.title(title)

        # Histogram of intensities
        plt.subplot(2, 2, 2)
        plt.hist(reconstruction_db.flatten(), bins=100, edgecolor='black')
        plt.xlabel('Intensity (dB)')
        plt.ylabel('Count')
        plt.title('Intensity Distribution')
        plt.axvline(threshold_db, color='r', linestyle='--', label=f'Threshold ({threshold_db} dB)')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Max projection along Z (if 3D) or copy of main view (if 2D)
        plt.subplot(2, 2, 3)
        if reconstruction_db.ndim == 3:
            max_z = np.max(reconstruction_db, axis=2)
            plt.imshow(
                max_z.T,
                vmin=threshold_db,
                vmax=0,
                cmap='jet',
                extent=[aabb_min[0], aabb_max[0], aabb_min[1], aabb_max[1]],
                aspect='auto',
                origin='lower'
            )
            plt.title('Max Projection (Z-axis)')
        else:
            # For 2D data, show the same as main reconstruction
            plt.imshow(
                reconstruction_db[..., ::-1].T,
                vmin=threshold_db,
                vmax=0,
                cmap='jet',
                extent=[aabb_min[0], aabb_max[0], aabb_min[1], aabb_max[1]],
                aspect='auto',
                origin='lower'
            )
            plt.title('2D Reconstruction (copy)')
        plt.colorbar(label='Intensity (dB)')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')

        # Statistics text
        plt.subplot(2, 2, 4)
        plt.axis('off')

        stats_text = f"""
Reconstruction Statistics:
━━━━━━━━━━━━━━━━━━━━━━━━━━
Shape: {reconstruction_db.shape}
Min: {reconstruction_db.min():.2f} dB
Max: {reconstruction_db.max():.2f} dB
Mean: {reconstruction_db.mean():.2f} dB
Std: {reconstruction_db.std():.2f} dB
Dynamic Range: {reconstruction_db.max() - reconstruction_db.min():.2f} dB

AABB Bounds:
  X: [{aabb_min[0]:.3f}, {aabb_max[0]:.3f}] m
  Y: [{aabb_min[1]:.3f}, {aabb_max[1]:.3f}] m
  Z: [{aabb_min[2]:.3f}, {aabb_max[2]:.3f}] m

Above Threshold ({threshold_db} dB):
  {np.sum(reconstruction_db > threshold_db):,} / {reconstruction_db.size:,} voxels
  ({100 * np.sum(reconstruction_db > threshold_db) / reconstruction_db.size:.2f}%)
        """

        plt.text(0.1, 0.5, stats_text, fontsize=10, family='monospace',
                verticalalignment='center')

        plt.tight_layout()
        plt.show()

    def print_data_summary(self, data: Dict, metadata: Optional[Dict] = None):
        """Print a summary of the loaded data."""
        print("\n" + "=" * 70)
        print("DATA SUMMARY")
        print("=" * 70)

        # Raw signal info
        if 'raw_signal' in data:
            raw = data['raw_signal']
            print(f"\nRaw Signal:")
            print(f"  Shape: {raw.shape}")
            print(f"  Dtype: {raw.dtype}")
            print(f"  Size: {raw.nbytes / 1024 / 1024:.2f} MB")
            magnitude = np.abs(raw)
            print(f"  Magnitude: min={magnitude.min():.2e}, max={magnitude.max():.2e}, mean={magnitude.mean():.2e}")
            non_zero = np.count_nonzero(magnitude > 1e-15)
            print(f"  Non-zero elements: {non_zero:,} / {magnitude.size:,} ({100*non_zero/magnitude.size:.1f}%)")

        # Reconstruction info
        if 'reconstruction_db' in data:
            recon = data['reconstruction_db']
            print(f"\nReconstruction (dB):")
            print(f"  Shape: {recon.shape}")
            print(f"  Dtype: {recon.dtype}")
            print(f"  Size: {recon.nbytes / 1024 / 1024:.2f} MB")
            print(f"  Intensity: min={recon.min():.2f} dB, max={recon.max():.2f} dB, mean={recon.mean():.2f} dB")
            print(f"  Dynamic Range: {recon.max() - recon.min():.2f} dB")

        # Antenna positions
        if 'Tx' in data:
            print(f"\nTransmit Antennas:")
            print(f"  Shape: {data['Tx'].shape}")
            print(f"  Positions (first 3):\n{data['Tx'][:3]}")

        if 'Rx' in data:
            print(f"\nReceive Antennas:")
            print(f"  Shape: {data['Rx'].shape}")
            print(f"  Positions (first 3):\n{data['Rx'][:3]}")

        # Frequency info
        if 'freq' in data:
            freq = data['freq']
            print(f"\nFrequencies:")
            print(f"  Count: {len(freq)}")
            print(f"  Range: {freq.min() / 1e9:.2f} - {freq.max() / 1e9:.2f} GHz")
            print(f"  Bandwidth: {(freq.max() - freq.min()) / 1e9:.2f} GHz")

        # Bounding box
        if 'aabb_min' in data and 'aabb_max' in data:
            print(f"\nBounding Box:")
            print(f"  Min: {data['aabb_min']}")
            print(f"  Max: {data['aabb_max']}")
            print(f"  Size: {data['aabb_max'] - data['aabb_min']}")

        # Config info
        if 'config' in data:
            print(f"\nConfiguration:")
            for key, value in data['config'].items():
                if not isinstance(value, np.ndarray) or value.size <= 5:
                    print(f"  {key}: {value}")

        # Alignment info
        if 'alignment_info' in data:
            print(f"\nAlignment Info:")
            for key, value in data['alignment_info'].items():
                if not isinstance(value, np.ndarray) or value.size <= 5:
                    print(f"  {key}: {value}")

        # Metadata
        if metadata:
            print(f"\nMetadata:")
            print(f"  Model ID: {metadata.get('model_id', 'N/A')}")
            print(f"  Augmentation: {metadata.get('augmentation', 'N/A')}")
            print(f"  Ray Levels: {metadata.get('ray_levels', 'N/A')}")
            print(f"  Output Formats: {metadata.get('output_formats', {})}")

            if 'simulation_parameters' in metadata:
                print(f"  Simulation Parameters:")
                for key, value in metadata['simulation_parameters'].items():
                    print(f"    {key}: {value}")

        print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Load and verify radar simulation data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '--dataset_dir',
        type=str,
        default="/mnt/home/taha.hussain@ad.five-d.ai/Dataset/data/dataset",
        help="Path to dataset directory"
    )

    parser.add_argument(
        '--model',
        type=str,
        help="Model ID to load (e.g., 'model_001'). If not specified, lists available models."
    )

    parser.add_argument(
        '--config',
        type=str,
        default='original',
        help="Configuration name (e.g., 'original', 'augmentation1')"
    )

    parser.add_argument(
        '--sample_count',
        type=str,
        help="Sample count suffix (e.g., '1e6')"
    )

    parser.add_argument(
        '--format',
        type=str,
        choices=['h5', 'mat', 'npy'],
        default='h5',
        help="File format to load"
    )

    parser.add_argument(
        '--visualize',
        action='store_true',
        help="Visualize the reconstruction"
    )

    parser.add_argument(
        '--list_models',
        action='store_true',
        help="List all available models"
    )

    parser.add_argument(
        '--list_configs',
        action='store_true',
        help="List all configurations for the specified model"
    )

    args = parser.parse_args()

    # Initialize loader
    try:
        loader = RadarDataLoader(args.dataset_dir)
    except ValueError as e:
        print(f"Error: {e}")
        return 1

    # List models if requested
    if args.list_models or not args.model:
        models = loader.list_models()
        print(f"\nAvailable models in {args.dataset_dir}:")
        print("-" * 50)
        for model in models:
            print(f"  {model}")
        print(f"\nTotal: {len(models)} models")
        if not args.model:
            print("\nUse --model <model_id> to load a specific model")
            return 0

    # List configurations if requested
    if args.list_configs:
        configs = loader.list_configurations(args.model)
        print(f"\nConfigurations for {args.model}:")
        print("-" * 50)
        for config in configs:
            print(f"  {config}")
        print(f"\nTotal: {len(configs)} configurations")
        return 0

    # Load data
    try:
        print(f"\nLoading data...")
        print(f"  Model: {args.model}")
        print(f"  Config: {args.config}")
        print(f"  Sample Count: {args.sample_count or 'default'}")
        print(f"  Format: {args.format}")

        # Load metadata
        metadata = loader.load_metadata(args.model, args.config)

        # Load data based on format
        if args.format == 'h5':
            data = loader.load_h5_data(args.model, args.config, args.sample_count)
        elif args.format == 'mat':
            data = loader.load_mat_data(args.model, args.config, args.sample_count)
        elif args.format == 'npy':
            data = loader.load_npy_data(args.model, args.config, args.sample_count)
        else:
            print(f"Unsupported format: {args.format}")
            return 1

        # Print summary
        loader.print_data_summary(data, metadata)

        # Visualize if requested
        if args.visualize:
            print("Generating visualization...")
            loader.visualize_reconstruction(
                data, args.model, args.config, args.sample_count
            )

        print("✅ Data loaded and verified successfully!")
        return 0

    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1
    except Exception as e:
        print(f"Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
