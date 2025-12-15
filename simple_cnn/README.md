# Simple CNN for Magnitude-Only SFCW Radar Denoising

This implementation provides a simplified CNN approach for denoising SFCW radar signals by working exclusively with magnitude information, discarding phase data entirely.

## Overview

Unlike the complex-valued frequency domain CNN in the main project, this simple CNN:

- **Processes only magnitude data** from complex signals
- **Uses standard real-valued convolutions** instead of complex operations
- **Implements encoder-decoder architecture** with skip connections option
- **Normalizes magnitude to [0,1] range** for stable training
- **Focuses on signal amplitude restoration** without phase reconstruction

## Architecture Options

### 1. SimpleMagnitudeCNN
Basic encoder-decoder architecture:
- Input: Magnitude-only signals (1, 128)
- Encoder: Progressive channel expansion with batch normalization
- Decoder: Progressive channel reduction back to single output
- Output: Denoised magnitude (1, 128)

### 2. SimpleMagnitudeCNNWithResidual
Enhanced version with residual blocks:
- Adds residual connections in the bottleneck
- Better gradient flow for deeper networks
- Improved feature learning capability

## Key Features

- **MODEL-LEVEL DATA SPLITTING**: Ensures no data leakage between train/val/test
- **Magnitude-only processing**: Simplified compared to complex-valued approaches
- **Configurable architecture**: Adjustable hidden channels and kernel sizes
- **Comprehensive evaluation**: Includes MSE, MAE, and RMSE metrics
- **Visualization tools**: Plots training progress and denoising results

## Usage

### Quick Demo
```bash
python demo_simple_cnn.py
```

### Training
```bash
# Quick test (5 models, 10 epochs)
python train_simple_cnn.py --config quick_test --model_type simple

# Fast training (20 models, 50 epochs) 
python train_simple_cnn.py --config fast --model_type residual

# Custom training
python train_simple_cnn.py --config default --model_type simple \\
    --batch_size 64 --num_epochs 100 --learning_rate 1e-4
```

### Evaluation
```bash
python evaluate_simple_cnn.py \\
    --checkpoint ./simple_cnn_saved_model/best_model.pth \\
    --model_type simple \\
    --output_dir ./evaluation_results
```

## Configuration Options

The `SimpleCNNConfig` class provides several preset configurations:

- **`quick_test()`**: 5 models, 10 epochs - for rapid testing
- **`fast_training()`**: 20 models, 50 epochs - for development
- **Default**: 10 models, 100 epochs - for standard training

### Key Parameters
```python
# Model architecture
input_channels: int = 1  # Magnitude only
hidden_channels: List[int] = [32, 64, 32, 16]
kernel_sizes: List[int] = [3, 3, 3, 3]
dropout_rate: float = 0.2

# Training
batch_size: int = 32
learning_rate: float = 1e-4
num_epochs: int = 100
```

## Data Processing

### Input Processing
1. Load complex SFCW data from HDF5 files
2. Extract magnitude: `magnitude = torch.abs(complex_signal)`
3. Normalize to [0,1]: `normalized = magnitude / max_magnitude`
4. Feed single-channel magnitude to CNN

### Output Processing
1. CNN outputs denoised normalized magnitude
2. Denormalize: `denoised = output * max_magnitude`
3. Result is clean magnitude signal

## Comparison with Main Model

| Aspect | Simple CNN | Main FDCVCNN |
|--------|------------|--------------|
| **Input** | Magnitude only (1D) | Complex (real + imag) |
| **Operations** | Standard convolutions | Complex convolutions |
| **Parameters** | ~50K-200K | ~500K-1M |
| **Training Speed** | Faster | Slower |
| **Phase Info** | Discarded | Preserved |
| **Use Case** | Amplitude denoising | Full signal restoration |

## Model Output Structure

```
simple_cnn_saved_model/
├── best_model.pth           # Best validation loss model
├── checkpoint_epoch_5.pth   # Periodic checkpoints
└── demo_simple_model.pth    # Demo results

demo_output/
├── magnitude_training_log.csv
└── magnitude_training.log

demo_plots/
├── magnitude_training_progress.png
└── magnitude_sample_results.png
```

## Performance Metrics

The implementation tracks:
- **MSE (Mean Squared Error)**: Primary loss function
- **MAE (Mean Absolute Error)**: L1 distance metric  
- **RMSE (Root Mean Squared Error)**: Standard deviation of errors

## Benefits of Magnitude-Only Approach

1. **Simplicity**: Standard CNN operations, no complex arithmetic
2. **Speed**: Faster training and inference
3. **Memory**: Lower memory usage (half the data)
4. **Stability**: No phase unwrapping issues
5. **Interpretability**: Direct magnitude improvement visualization

## Limitations

1. **Phase Loss**: Cannot reconstruct complete complex signal
2. **Information Loss**: Discards potentially useful phase relationships
3. **Limited Applications**: Suitable only when phase is not critical
4. **Reduced Fidelity**: May miss subtle signal characteristics in phase

## Files Structure

```
simple_cnn/
├── __init__.py           # Module initialization
├── config.py             # Configuration classes
├── dataset.py            # Magnitude-only dataset loader
├── model.py              # CNN architectures
└── trainer.py            # Training and evaluation logic

# Scripts
├── train_simple_cnn.py   # Main training script
├── evaluate_simple_cnn.py # Evaluation script
└── demo_simple_cnn.py     # Quick demo
```

## Dependencies

Same as main project:
- PyTorch
- NumPy  
- Matplotlib
- h5py
- scikit-learn

## Future Enhancements

Potential improvements:
1. **Attention mechanisms** for better feature focus
2. **Multi-scale processing** with different kernel sizes
3. **Adversarial training** for perceptual quality
4. **Transfer learning** from pre-trained models
5. **Ensemble methods** combining multiple models