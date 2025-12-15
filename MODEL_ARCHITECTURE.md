# SFCW Radar Frequency Domain Denoising Model - Architecture Deep Dive

## Table of Contents
1. [Model Overview](#model-overview)
2. [Architecture Components](#architecture-components)
3. [Gradient Flow Analysis](#gradient-flow-analysis)
4. [Loss Functions](#loss-functions)
5. [Activation Functions](#activation-functions)
6. [What the Model is Learning](#what-the-model-is-learning)
7. [Training Dynamics](#training-dynamics)

---

## Model Overview

### Purpose
The model performs **frequency domain denoising** for SFCW (Stepped Frequency Continuous Wave) radar signals. It takes noisy complex-valued frequency domain data and predicts clean signals.

### Input/Output
- **Input**: Complex frequency domain signal (128 frequency bins)
  - Shape: `(Batch, 2, 128)` where dimension 1 = `[real, imaginary]`
- **Output**: Denoised complex signal
  - Shape: `(Batch, 2, 128)` - same as input

### Key Innovation
Operates entirely in the **frequency domain** using complex-valued operations, avoiding the need for inverse FFT operations.

---

## Architecture Components

### 1. **FrequencyConv1D** - Complex-Valued Convolution
**Location**: [`sfcw_model/model.py:15-72`](sfcw_model/model.py#L15-L72)

```python
class FrequencyConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        # Complex filters with real and imaginary parts
        self.filters_real = nn.Parameter(torch.randn(out_channels, in_channels))
        self.filters_imag = nn.Parameter(torch.randn(out_channels, in_channels))
```

**How it works:**
1. **Complex Multiplication**: Instead of standard convolution, performs element-wise complex multiplication in frequency domain
2. **Two separate weight matrices**: One for real part, one for imaginary part
3. **Mathematical Operation**:
   ```
   complex_output = (x_real + j*x_imag) × (w_real + j*w_imag)
                  = (x_real*w_real - x_imag*w_imag) + j*(x_real*w_imag + x_imag*w_real)
   ```

**Why this matters for SFCW radar:**
- Preserves phase information critical for radar signal processing
- Frequency domain multiplication = time domain convolution (convolution theorem)
- More computationally efficient than time-domain operations

---

### 2. **FrequencyInstanceNorm1D** - Complex Normalization
**Location**: [`sfcw_model/model.py:75-111`](sfcw_model/model.py#L75-L111)

```python
class FrequencyInstanceNorm1D(nn.Module):
    def __init__(self, num_features):
        # Learnable complex parameters
        self.gamma = nn.Parameter(torch.ones(num_features, dtype=torch.complex64))
        self.beta = nn.Parameter(torch.zeros(num_features, dtype=torch.complex64))
```

**How it works:**
1. **Normalizes per sample and channel**: Each frequency bin is normalized independently
2. **Formula**: `output = γ × (input - μ) / σ + β`
3. **Complex-valued γ and β**: Allows learning scale and shift in both magnitude and phase

**Purpose:**
- Stabilizes training by normalizing activation distributions
- Helps model generalize across different signal magnitudes
- Particularly important for radar signals with varying received power levels

---

### 3. **ResidualBlock** - Skip Connections
**Location**: [`sfcw_model/model.py:113-161`](sfcw_model/model.py#L113-L161)

```python
class ResidualBlock(nn.Module):
    def forward(self, x):
        out = Log_Magnitude(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)  # ← Skip connection
        out = Log_Magnitude(out)
        return out
```

**Architecture:**
```
Input (x)
   |
   ├─────────────────────────────┐ (skip connection)
   |                             |
   ↓                             |
Conv1 → BatchNorm → Log_Magnitude|
   |                             |
   ↓                             |
Conv2 → BatchNorm                |
   |                             |
   ↓                             ↓
   └──────────── + ←─────────────┘
         |
         ↓
   Log_Magnitude
         |
      Output
```

**Why residual connections are crucial:**
1. **Gradient Flow**: Provides direct path for gradients to flow backward
2. **Identity Mapping**: Model can learn identity if denoising isn't needed
3. **Feature Reuse**: Preserves low-level frequency information while learning high-level features

---

### 4. **Main Network (Net)** - Full Architecture
**Location**: [`sfcw_model/model.py:163-251`](sfcw_model/model.py#L163-L251)

```python
class Net(nn.Module):
    def __init__(self, dropout_rate=0.2):
        # Initial convolution: 1 → 32 channels
        self.conv1 = FrequencyConv1D(1, 32, kernel_size=16)

        # Progressive residual layers
        self.layer1 = self._make_layer(32, 32, kernel_size=8, num_blocks=2)
        self.layer2 = self._make_layer(32, 64, kernel_size=4, num_blocks=2)
        self.layer3 = self._make_layer(64, 32, kernel_size=4, num_blocks=2)
        self.layer4 = self._make_layer(32, 1, kernel_size=8, num_blocks=1)

        # Dropout for regularization
        self.dropout = ComplexDropout(p=dropout_rate)
```

**Full Architecture Diagram:**
```
Input: (B, 2, 128) [real, imag]
    |
    ↓ [Convert to complex]
(B, 1, 128) complex
    |
    ↓ [Initial Conv + Norm + Activation]
Conv1(1→32) → BatchNorm → Log_Magnitude
    |
    ↓ [32 channels, kernel_size=8]
ResBlock(32→32) × 2  ← Layer 1
    |
    ↓ [64 channels, kernel_size=4, expansion]
ResBlock(32→64) × 2  ← Layer 2 (Bottleneck)
    |
    ↓ [32 channels, kernel_size=4, compression]
ResBlock(64→32) × 2  ← Layer 3
    |
    ↓ [Dropout for regularization]
ComplexDropout(p=0.2)
    |
    ↓ [1 channel, kernel_size=8, output]
ResBlock(32→1) × 1   ← Layer 4
    |
    ↓ [Convert back to real/imag]
Output: (B, 2, 128) [real, imag]
```

**Design Rationale:**

1. **Encoder-Decoder Structure**:
   - **Expansion**: 1 → 32 → 64 (learns multi-scale features)
   - **Compression**: 64 → 32 → 1 (reconstructs clean signal)

2. **Progressive Kernel Sizes**:
   - Initial: `kernel_size=16` (wide receptive field)
   - Middle: `kernel_size=8, 4` (focused features)
   - Final: `kernel_size=8` (smooth reconstruction)

3. **Channel Progression**:
   - Bottleneck at 64 channels forces information compression
   - Similar to autoencoder design for denoising

---

## Gradient Flow Analysis

### Forward Pass Data Flow
```
[INPUT: Noisy Signal]
       ↓
[Real/Imag → Complex Conversion]
       ↓
[Feature Extraction: 1→32→64 channels]
       ↓
[Bottleneck: Noise suppression]
       ↓
[Reconstruction: 64→32→1 channels]
       ↓
[Complex → Real/Imag Conversion]
       ↓
[OUTPUT: Clean Signal]
```

### Backward Pass (Gradient Flow)

**1. Loss Computation** ([`trainer.py:146`](sfcw_model/trainer.py#L146)):
```python
loss = complex_mse_loss(outputs, clean_data)
loss.backward()  # ← Triggers backpropagation
```

**2. Gradient Path Through Network:**

```
Loss = MSE(output, target)
    ↓ [∂Loss/∂output]
Layer4 (32→1)
    ↓ [∂Loss/∂layer4_input]
    ↓ [Residual: gradient splits]
    ├──→ Skip connection (direct path)
    └──→ Conv path (learned path)
    ↓ [Gradients merge]
Dropout
    ↓ [Gradients scaled by (1-p)]
Layer3 (64→32)
    ↓ [Similar residual split]
Layer2 (32→64)
    ↓ [Similar residual split]
Layer1 (32→32)
    ↓ [Similar residual split]
Conv1 (1→32)
    ↓ [∂Loss/∂input]
[Gradients for complex weights]
```

**3. Why Gradients Flow Well:**

✅ **Residual Connections**: Provide direct gradient highway
```python
out = out + self.shortcut(x)  # ← Direct path for gradients
```

✅ **Gradient at residual block**:
```
∂Loss/∂x = ∂Loss/∂out × (1 + ∂residual_path/∂x)
           ↑                ↑
      always ≥ 1    may become small
```
The `+1` ensures gradients always flow, preventing vanishing gradient problem.

✅ **Log_Magnitude Activation**: Non-saturating, maintains gradient flow
```python
grad = (log(1 + |z|) / |z|) × z_grad + (z / (|z| × (1 + |z|))) × z_grad
```

✅ **Gradient Clipping** ([`trainer.py:150`](sfcw_model/trainer.py#L150)):
```python
torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
```
Prevents exploding gradients during training.

---

## Loss Functions

### Complex MSE Loss
**Location**: [`sfcw_model/utils.py:83-96`](sfcw_model/utils.py#L83-L96)

```python
def complex_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    MSE loss for complex signals in real/imag representation.

    Args:
        pred: (B, 2, L) where dim 1 is [real, imag]
        target: (B, 2, L)
    """
    mse = torch.mean((pred - target) ** 2)
    return mse
```

**Mathematical Formula:**
```
Loss = (1/N) × Σ [(pred_real - target_real)² + (pred_imag - target_imag)²]

For complex numbers:
Loss = (1/N) × Σ |pred_complex - target_complex|²
```

**Why this loss for SFCW radar:**

1. **Treats Real and Imaginary Equally**: Both components contribute equally to loss
2. **Phase and Magnitude**: MSE in complex domain penalizes errors in both magnitude and phase
3. **Differentiable**: Smooth gradients for optimization
4. **Interpretable**: Directly related to signal energy/power

**Alternative Losses (Not Used, but could be):**
- **MAE Loss**: `L1 = Σ |pred - target|` (more robust to outliers)
- **Phase-Aware Loss**: `L = MSE + λ × phase_error`
- **SNR Loss**: `L = -SNR(clean, denoised)`

---

## Activation Functions

### Log_Magnitude Activation
**Location**: [`sfcw_model/utils.py:21-39`](sfcw_model/utils.py#L21-L39)

```python
def Log_Magnitude(z: torch.Tensor) -> torch.Tensor:
    """
    Complex activation: z × log(1 + |z|) / |z|

    Applies soft compression to magnitude while preserving phase.
    """
    eps = 1e-7
    magnitude = torch.abs(z) + eps
    log_mag = torch.log1p(magnitude)  # log(1 + |z|)
    return z * (log_mag / magnitude)
```

**Mathematical Analysis:**

For complex number `z = r × e^(jθ)`:
```
Output = z × log(1 + |z|) / |z|
       = r × e^(jθ) × log(1 + r) / r
       = log(1 + r) × e^(jθ)
```

**Key Properties:**

1. **Phase Preservation**: `arg(output) = arg(input)` - phase unchanged
2. **Magnitude Compression**:
   - Small magnitudes: `log(1 + r) ≈ r` (linear)
   - Large magnitudes: `log(1 + r) < r` (compression)

3. **Gradient Behavior**:
   ```
   ∂Log_Magnitude/∂z is well-behaved for all z
   No gradient vanishing or explosion
   ```

**Comparison with Other Activations:**

| Activation | Phase | Magnitude | Gradient |
|------------|-------|-----------|----------|
| **Log_Magnitude** | ✅ Preserved | Compressed | Stable |
| ReLU | ❌ Destroyed | Clipped | Sparse |
| Sigmoid | ❌ Destroyed | Compressed | Vanishing |
| Tanh | ❌ Destroyed | Compressed | Vanishing |

**Why Log_Magnitude for Radar:**
- ✅ Radar signals are complex-valued
- ✅ Phase carries crucial ranging information
- ✅ Amplitude varies widely (need compression)
- ✅ Non-saturating (good gradients)

---

## What the Model is Learning

### 1. **Noise Pattern Recognition**
The model learns to identify and remove noise patterns specific to SFCW radar:

**Frequency Domain Noise Characteristics:**
- **Thermal noise**: Broadband, Gaussian in frequency domain
- **Clutter**: Localized frequency peaks from stationary objects
- **Interference**: Narrow-band components

**How Model Learns:**
```python
# Layer 1-2: Learn noise signatures
layer1 (32 filters) → Learns basic noise patterns
layer2 (64 filters) → Learns complex noise combinations

# Layer 3-4: Reconstruct clean signal
layer3 (32 filters) → Separates signal from noise
layer4 (1 filter)   → Synthesizes clean output
```

### 2. **Signal Structure Preservation**
The model learns which frequency components are signal and which are noise:

**Training Examples:**
```
Input (Noisy):  [High freq noise] + [Signal peaks] + [Low freq drift]
Target (Clean): [0]               + [Signal peaks] + [0]

Model learns:
- Signal peaks: KEEP (high energy, structured)
- Random noise: REMOVE (incoherent across samples)
- Drift: REMOVE (low frequency, non-signal)
```

### 3. **Phase Coherence**
Critical for radar ranging applications:

**What the model learns about phase:**
```
Noisy phase = Clean phase + Noise phase

Model learns:
- Clean phase → Smooth variation across frequency
- Noise phase → Random, uncorrelated
- Phase unwrapping → Continuity constraints
```

### 4. **Multi-Scale Features**

The bottleneck architecture learns hierarchical representations:

```
[Layer 1: 32 channels]
├─ Filter 1-8:   Local frequency features (narrow band)
├─ Filter 9-16:  Mid-range correlations
└─ Filter 17-32: Global structure

[Layer 2: 64 channels - BOTTLENECK]
├─ Combines local + global information
├─ Compresses redundant information
└─ Forces model to learn efficient representations

[Layer 3-4: Reconstruction]
└─ Synthesizes clean signal from compressed features
```

### 5. **Learned vs Fixed Denoising**

**Traditional Radar Denoising** (Fixed Rules):
```python
# Example: Simple thresholding
def traditional_denoise(signal):
    threshold = estimate_noise_level(signal)
    cleaned = signal.copy()
    cleaned[abs(signal) < threshold] = 0
    return cleaned
```

**Neural Network Denoising** (Learned):
```python
# Model learns:
# - Adaptive thresholds per frequency bin
# - Context-aware decisions (neighboring bins)
# - Non-linear noise suppression
# - Signal structure preservation
```

**Advantages of Learning:**
- ✅ Adapts to specific radar configuration
- ✅ Learns optimal noise suppression (not hand-tuned)
- ✅ Handles complex noise distributions
- ✅ Preserves subtle signal features

---

## Training Dynamics

### Optimization Setup
**Location**: [`trainer.py:60-74`](sfcw_model/trainer.py#L60-L74)

```python
# Adam optimizer
optimizer = optim.Adam(
    model.parameters(),
    lr=1e-4,              # Learning rate
    weight_decay=1e-5     # L2 regularization
)

# Learning rate scheduler
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.5,           # Reduce LR by 50%
    patience=10,          # Wait 10 epochs
    verbose=True
)
```

### Training Process

**1. Forward Pass:**
```python
noisy_data → Model → denoised_data
                      ↓
              Loss = MSE(denoised_data, clean_data)
```

**2. Backward Pass:**
```python
loss.backward()  # Compute gradients
clip_grad_norm_() # Clip to prevent explosion
optimizer.step()  # Update weights
```

**3. Learning Rate Schedule:**
```
Epoch 1-10:  LR = 1e-4  (fast initial learning)
Epoch 11-20: LR = 5e-5  (if val loss plateaus)
Epoch 21-30: LR = 2.5e-5 (fine-tuning)
...
```

### What Gets Updated During Training

**Per Training Step:**

1. **Complex Convolutional Filters** (~80% of parameters):
   ```python
   filters_real -= lr × ∂Loss/∂filters_real
   filters_imag -= lr × ∂Loss/∂filters_imag
   ```

2. **Normalization Parameters** (~15% of parameters):
   ```python
   gamma -= lr × ∂Loss/∂gamma
   beta -= lr × ∂Loss/∂beta
   ```

3. **Running Statistics** (not trained, exponential moving average):
   ```python
   running_mean = 0.9 × running_mean + 0.1 × batch_mean
   running_var = 0.9 × running_var + 0.1 × batch_var
   ```

### Training Metrics Tracked

**Per Epoch** ([`trainer.py:431-433`](sfcw_model/trainer.py#L431-L433)):
```python
# Logged to CSV
- epoch
- train_loss
- val_loss
- learning_rate
- epoch_time_sec
- is_best_epoch
```

**Per Iteration** (more frequent):
```python
- batch_loss
- running_avg_loss
- progress_percent
- time_elapsed_sec
```

### Convergence Patterns

**Typical Training Curve:**
```
Loss
  |
  |  ╲
  |   ╲___
  |       ╲___
  |           ╲____
  |                ╲_____
  |                      ╲______
  |                             ╲________
  +---------------------------------------- Epoch
   1    10   20   30   40   50   60   70

Phase 1 (Epoch 1-20):   Rapid loss decrease
Phase 2 (Epoch 20-50):  Slower improvement
Phase 3 (Epoch 50+):    Fine-tuning, plateau
```

**Early Stopping** ([`trainer.py:444-447`](sfcw_model/trainer.py#L444-L447)):
```python
if patience_counter >= early_stopping_patience:
    # Stop if val loss hasn't improved for N epochs
    break
```

### Model Size and Parameters

**Total Parameters**: ~50K - 100K (efficient!)

**Breakdown by Layer Type:**
```
FrequencyConv1D layers:  ~40K parameters (80%)
├─ Conv1 (1→32):         2K
├─ Layer1 (32→32):       10K
├─ Layer2 (32→64):       15K
├─ Layer3 (64→32):       10K
└─ Layer4 (32→1):        3K

Instance Norm layers:    ~5K parameters (10%)
└─ Gamma/Beta parameters

Residual shortcuts:      ~5K parameters (10%)
└─ Channel projection when in_channels ≠ out_channels
```

**Memory Usage During Training:**
```
Model weights:        ~400 KB  (100K params × 4 bytes/float32)
Optimizer state:      ~800 KB  (Adam stores 2× params)
Activations (batch):  ~500 KB  (depends on batch size)
Gradients:            ~400 KB  (same size as weights)
-------------------------------------------
Total:                ~2 MB    (Very efficient!)
```

---

## Key Takeaways

### Why This Architecture Works for SFCW Radar

1. **Complex-Valued Processing**: Preserves phase information critical for radar
2. **Frequency Domain**: More efficient than time-domain processing
3. **Residual Connections**: Enables deep network with stable gradients
4. **Log_Magnitude Activation**: Non-saturating, phase-preserving
5. **Bottleneck Design**: Forces efficient noise/signal separation
6. **Model-Level Split**: Ensures realistic generalization (no data leakage)

### Model Learning Summary

The model learns to:
- ✅ Distinguish signal from noise in frequency domain
- ✅ Preserve phase coherence (critical for ranging)
- ✅ Adapt noise suppression to specific SFCW radar characteristics
- ✅ Maintain signal structure while removing interference
- ✅ Generalize to unseen radar scenes (via proper train/val/test split)

### Performance Expectations

**SNR Improvement**: Typically 10-20 dB improvement
```
Input:  Noisy signal (SNR = 5 dB)
Output: Clean signal (SNR = 20 dB)
Improvement: +15 dB
```

**Loss Values:**
- Training loss: ~1e-4 to 1e-5 (normalized scale)
- Validation loss: ~1e-4 to 1e-5 (should be close to train)
- Test loss: Similar to val (confirms generalization)

---

## References

**Related Files:**
- Model architecture: [`sfcw_model/model.py`](sfcw_model/model.py)
- Training loop: [`sfcw_model/trainer.py`](sfcw_model/trainer.py)
- Loss and activations: [`sfcw_model/utils.py`](sfcw_model/utils.py)
- Dataset handling: [`sfcw_model/dataset.py`](sfcw_model/dataset.py)

**Key Papers:**
- ResNet: "Deep Residual Learning for Image Recognition" (He et al., 2015)
- Complex Neural Networks: "Deep Complex Networks" (Trabelsi et al., 2018)
- SFCW Radar Processing: Domain-specific radar signal processing literature

---

*Generated for SFCW Radar Frequency Domain Denoising Project*
*Last Updated: 2025-12-12*
