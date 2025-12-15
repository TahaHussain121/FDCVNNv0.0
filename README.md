# SFCW Radar Frequency Domain Denoising

A PyTorch implementation of complex-valued convolutional neural networks for denoising SFCW (Stepped Frequency Continuous Wave) radar signals in the frequency domain.

## Overview

This project implements a deep learning solution for denoising SFCW radar signals using frequency domain processing. The neural network operates directly on complex-valued frequency domain data, leveraging the inherent structure of radar signals for effective noise reduction.

### Key Features

- **Complex-valued neural networks** optimized for frequency domain processing
- **Modular architecture** with comprehensive logging and configuration management
- **Custom loss functions** designed for complex-valued data
- **Comprehensive training pipeline** with checkpointing and visualization
- **Flexible dataset loading** from HDF5 files with automatic train/val/test splitting

## Dataset Structure

The training data consists of paired HDF5 files:
- `data_1e+05.h5`: Noisy radar signals (input)
- `data_1e+07.h5`: Clean radar signals (target/ground truth)

Each file contains frequency domain representations of SFCW radar signals from multiple models, with complex values stored as real/imaginary pairs.

## Installation

### Requirements
- Python 3.8+
- PyTorch 1.8+
- NumPy
- Matplotlib
- h5py

### Setup
1. Clone the repository
2. Install dependencies:
   ```bash
   pip install torch numpy matplotlib h5py
   ```
3. Place your dataset files in the `dataset/` directory

## Usage

### Quick Start

Using the modular training script:

```bash
# Basic training with default settings
python train.py --data-dir ./dataset

# Training with custom parameters
python train.py \
    --data-dir ./dataset \
    --epochs 150 \
    --batch-size 64 \
    --learning-rate 1e-4 \
    --output-dir ./results

# High quality training preset
python train.py --config high_quality --evaluate

# Resume from checkpoint
python train.py --resume ./output/checkpoints/best_model.pt
```

### Advanced Usage

Using the Python API directly:

```python
from sfcw_model import TrainingConfig, SFCWDataset, SFCWTrainer, setup_logging

# Setup logging
setup_logging(level='INFO', log_file='training.log')

# Create configuration
config = TrainingConfig(
    num_epochs=100,
    batch_size=128,
    learning_rate=1e-4,
    dropout_rate=0.2
)

# Load dataset
dataset = SFCWDataset(
    data_dir="./dataset",
    noisy_file="data_1e+05.h5",
    clean_file="data_1e+07.h5"
)

# Split into train/val/test
train_data, val_data, test_data = dataset.get_splits()

# Create trainer and start training
trainer = SFCWTrainer(config)
trainer.train(train_data, val_data)

# Evaluate model
metrics = trainer.evaluate_model(test_data)
print(f"SNR Improvement: {metrics['avg_snr_improvement_db']:.2f} dB")
```

## Architecture

### Neural Network Components

1. **FrequencyConv1D**: Custom convolution layer for frequency domain processing
2. **FrequencyInstanceNorm1D**: Instance normalization for complex-valued features
3. **ResidualBlock**: Residual connections with complex activations
4. **ComplexDropout**: Dropout regularization for complex-valued tensors

### Training Pipeline

The training system includes:
- **Automatic mixed precision** training for GPU efficiency
- **Learning rate scheduling** with plateau detection
- **Model checkpointing** with best model saving
- **Comprehensive logging** with training visualizations
- **SNR-based evaluation** metrics

## Configuration

The training can be configured using:

- **Command line arguments**: For quick parameter changes
- **Configuration presets**: `default`, `fast`, `high_quality`
- **Python configuration objects**: For programmatic control

### Configuration Options

```python
config = TrainingConfig(
    # Training parameters
    num_epochs=100,
    batch_size=128,
    learning_rate=1e-4,
    weight_decay=1e-5,
    dropout_rate=0.2,
    
    # Data parameters
    train_ratio=0.8,
    val_ratio=0.1,
    random_seed=42,
    
    # Output settings
    output_dir='./output',
    save_interval=10,
    plot_interval=5
)
```

## Results

The model achieves significant noise reduction on SFCW radar signals:

- **Training**: ~176,000 samples from 10 radar models
- **Performance**: Typical SNR improvements of 15-25 dB
- **Speed**: GPU training with NVIDIA RTX 4070 Ti SUPER
- **Memory**: ~57K parameters, efficient for real-time applications

### Example Outputs

The training produces:
- Loss curves and learning rate schedules
- Before/after denoising visualizations
- SNR improvement statistics
- Model checkpoints for deployment

## Project Structure

```
FDCVNNv0.0/
├── sfcw_model/              # Main package
│   ├── __init__.py          # Package exports
│   ├── config.py            # Configuration management
│   ├── dataset.py           # Dataset loading and preprocessing
│   ├── model.py             # Neural network architecture
│   ├── trainer.py           # Training pipeline
│   └── utils.py             # Utility functions
├── train.py                 # Main training script
├── analyze_dataset.py       # Dataset analysis tool
├── SFCW.py                  # Legacy monolithic script
└── dataset/                 # Data directory
    ├── data_1e+05.h5        # Noisy signals
    └── data_1e+07.h5        # Clean signals
```

## Monitoring and Logging

The system provides comprehensive monitoring:

- **Real-time training logs** with loss and metrics tracking
- **Training history plots** saved automatically
- **Model evaluation** with SNR improvement analysis
- **Checkpoint management** for resuming interrupted training
- **GPU memory and utilization** monitoring

## Advanced Features

### Model Evaluation
```python
# Detailed evaluation with visualizations
metrics = trainer.evaluate_model(test_dataset, num_samples=10)

# Metrics include:
# - Test loss
# - Average SNR improvement
# - Per-sample visualizations
```

### Custom Loss Functions
The package includes specialized loss functions for complex-valued data:
```python
from sfcw_model import complex_mse_loss

loss = complex_mse_loss(predicted_complex, target_complex)
```

### Visualization Tools
```python
from sfcw_model import plot_denoising_results

plot_denoising_results(
    noisy_signal, clean_signal, denoised_signal,
    title="Denoising Results",
    save_path="result.png"
)
```

## Legacy Code

The original scripts from the FDCVCNN paper are preserved in the `original_scripts/` directory for reference. The main SFCW radar denoising functionality has been modernized and reorganized into the new modular structure.

## Contributing

This project uses a modular design for easy extension:

1. **Add new model architectures** in `model.py`
2. **Implement new loss functions** in `utils.py`
3. **Extend training strategies** in `trainer.py`
4. **Add configuration options** in `config.py`

## License

This project is available under the MIT License.

## Acknowledgments

This implementation builds upon research in frequency domain complex-valued neural networks for radar signal processing. The modular design enables research and development of advanced radar signal denoising techniques.