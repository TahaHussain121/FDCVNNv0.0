# HAR vs SFCW Model Comparison

This document compares the **original HAR (Human Activity Recognition)** model with your **current SFCW Radar Denoising** model, focusing on data processing, architecture, and key differences.

---

## 1. Problem Domain & Task

| Aspect | HAR Model (Original) | SFCW Model (Your Current) |
|--------|---------------------|---------------------------|
| **Task** | Classification (6 classes) | Denoising (Regression) |
| **Input Data** | RGB Images (3 channels, 50×50) | Complex SFCW Radar Signals (128 freq bins) |
| **Output** | Class labels (0-5) | Denoised frequency domain signal |
| **Domain** | Computer Vision / Image Classification | Signal Processing / Radar Denoising |
| **Metric** | Accuracy, Cross-Entropy Loss | SNR Improvement, Complex MSE |

---

## 2. Data Processing Pipeline

### 2.1 Input Data Format

#### HAR Model:
```python
# Input: RGB images (3 channels, 50×50 pixels)
- Original: Spatial domain images
- Shape: (batch, 3, 50, 50)
- Data type: Real-valued pixels [0, 1] after normalization
```

#### SFCW Model:
```python
# Input: Complex frequency domain signals
- Original: Pre-converted H5 files with complex FFT data
- Shape: (batch, 2, 128) where dim 1 = [real, imag]
- Data type: Complex-valued frequency bins
```

**Key Difference**: HAR starts with spatial images, SFCW starts with frequency domain signals already transformed.

---

### 2.2 Normalization Strategy

#### HAR Model (Image Normalization):
```python
# Step 1: Compute dataset statistics
def compute_mean_std(loader):
    mean = 0.0
    std = 0.0
    total_images_count = 0
    for images, _ in loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images_count += batch_samples
    mean /= total_images_count
    std /= total_images_count
    return mean, std

# Step 2: Apply channel-wise Z-score normalization
transform = transforms.Compose([
    transforms.Resize((50, 50)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)  # Per-channel z-score
])
```

**Normalization Type**:
- **Z-score normalization** (standardization) per RGB channel
- Formula: `(x - mean) / std`
- Makes each channel have **mean=0, std=1**
- Applied separately to R, G, B channels

#### SFCW Model (Complex Signal Normalization):
```python
# From dataset.py lines 295-320
def _normalize_data(self, noisy_tensor, clean_tensor):
    if self.scale_factor is None:
        # Compute max absolute value from both signals
        noisy_abs_max = noisy_tensor.abs().max().item()
        clean_abs_max = clean_tensor.abs().max().item()
        self.scale_factor = max(noisy_abs_max, clean_abs_max)

    # Scale to [-1, 1] range
    self.noisy_data = noisy_tensor / self.scale_factor
    self.clean_data = clean_tensor / self.scale_factor
```

**Normalization Type**:
- **Max absolute value normalization** (min-max variant)
- Formula: `x / max(|x|)`
- Scales magnitude to **[-1, 1]** range
- **Phase is preserved** (critical for radar)
- Same scale factor applied to both real and imaginary parts

---

### 2.3 Frequency Domain Transformation

#### HAR Model (Applied During Loading):
```python
class FFTDataset(Dataset):
    def __getitem__(self, idx):
        data, label = self.dataset[idx]  # Get normalized image
        fft_data = torch.zeros_like(data, dtype=torch.complex64)

        # Apply 2D FFT to each channel
        for i in range(data.shape[0]):  # Loop over RGB channels
            fft_channel = torch.fft.fft2(data[i])      # 2D FFT
            fft_data[i] = torch.fft.fftshift(fft_channel)  # Center DC component

        return fft_data, label

# Result: (batch, 3, 50, 50) complex tensor
```

**FFT Details**:
- **2D FFT** applied to each RGB channel independently
- **fftshift** centers the DC (zero frequency) component
- Done **on-the-fly** during data loading
- Normalized **BEFORE** FFT (important!)

#### SFCW Model (Pre-converted):
```python
# Data already in frequency domain from H5 files
# No FFT needed - signals are pre-processed
# Shape: (batch, 2, 128) where [real, imag] at 128 frequency bins

# In model forward pass (model.py line 230):
x_complex = torch.complex(x[:, 0:1, :], x[:, 1:2, :])
# Simply recombines real/imag into complex tensor
```

**FFT Details**:
- **Pre-converted** to frequency domain (1D FFT already applied)
- Stored as **real/imaginary pairs** in H5 files
- No runtime FFT computation needed
- Normalization applied **AFTER** loading (on frequency domain data)

---

### 2.4 Data Augmentation

#### HAR Model:
```python
# No augmentation in frequency domain
# Standard image augmentations before FFT:
# - Resize to 50×50
# - ToTensor
# - Z-score normalization

# Dataset has train/val/test splits by folder structure
train_dataset = datasets.ImageFolder(train_path, transform=transform)
```

**Augmentation Strategy**:
- No rotation, flipping, or color jittering mentioned
- Simple resize + normalize
- Augmentation configs in dataset: 'original', 'aug1', 'aug2', etc. (likely pre-augmented)

#### SFCW Model:
```python
# Multiple augmentation configurations loaded
configs = ['original', 'aug1', 'aug2', 'aug3', 'aug4']

# Each config represents different augmentation in original data
# Loaded from separate folders in H5 format
# All configs normalized with SAME scale factor (from training set)
```

**Augmentation Strategy**:
- **Pre-generated** augmentation configs stored separately
- **Model-level splitting** prevents data leakage
- All augmentations use consistent normalization scale

---

## 3. Model Architecture Comparison

### 3.1 Dimensionality

| Aspect | HAR Model | SFCW Model |
|--------|-----------|------------|
| **Convolution Type** | 2D (images) | 1D (signals) |
| **Input Dimensions** | (B, 3, 50, 50) | (B, 1, 128) complex |
| **Spatial/Temporal** | 2D spatial (H×W) | 1D frequency bins |
| **Filters** | 2D kernels (K×K) | 1D complex weights |

### 3.2 Architecture Depth

#### HAR Model:
```python
class Net(nn.Module):
    def __init__(self):
        self.conv1 = FrequencyConv2D(3, 64, kernel_size=50)  # 3 RGB → 64

        # 4 residual layers with increasing channels
        self.layer1 = self._make_layer(64, 64, kernel_size=25, num_blocks=1)
        self.layer2 = self._make_layer(64, 128, kernel_size=12, num_blocks=1)
        self.layer3 = self._make_layer(128, 256, kernel_size=6, num_blocks=1)
        self.layer4 = self._make_layer(256, 512, kernel_size=3, num_blocks=1)

        # Adaptive pooling after each layer
        self.pooling_layer = ComplexAdaptiveAvgPool2d(output_size=(25, 25))
        self.pooling_layer1 = ComplexAdaptiveAvgPool2d(output_size=(12, 12))
        self.pooling_layer2 = ComplexAdaptiveAvgPool2d(output_size=(6, 6))
        self.pooling_layer3 = ComplexAdaptiveAvgPool2d(output_size=(3, 3))

        # Final classification
        self.avgpool = ComplexAdaptiveMaxPool2d(output_size=(1, 1))
        self.fc2 = FrequencyLinear(512, 6)  # 512 → 6 classes
```

**Channel Progression**: 3 → 64 → 128 → 256 → 512 → 6 (classification bottleneck)

#### SFCW Model:
```python
class Net(nn.Module):
    def __init__(self, dropout_rate=0.2):
        # Initial convolution
        self.conv1 = FrequencyConv1D(1, 32, kernel_size=16)  # 1 → 32

        # 4 residual layers with encoder-decoder structure
        self.layer1 = self._make_layer(32, 32, kernel_size=8, num_blocks=2)
        self.layer2 = self._make_layer(32, 64, kernel_size=4, num_blocks=2)  # Encode
        self.layer3 = self._make_layer(64, 32, kernel_size=4, num_blocks=2)  # Decode
        self.layer4 = self._make_layer(32, 1, kernel_size=8, num_blocks=1)   # Back to 1

        # Dropout for regularization
        self.dropout = ComplexDropout(p=dropout_rate)
```

**Channel Progression**: 1 → 32 → 64 → 32 → 1 (autoencoder-like, **symmetric**)

---

### 3.3 Key Architectural Differences

| Component | HAR Model | SFCW Model |
|-----------|-----------|------------|
| **Structure** | Encoder only (classification) | Encoder-Decoder (denoising) |
| **Pooling** | Aggressive downsampling (50→25→12→6→3→1) | No pooling (maintains 128 length) |
| **Output Layer** | Fully connected (512→6 classes) | Convolutional (32→1 signal) |
| **Residual Blocks** | 1 block per layer | 2 blocks per layer (more capacity) |
| **Kernel Sizes** | Large→Small (50→25→12→6→3) | Small→Smaller (16→8→4) |

---

### 3.4 FrequencyConv Implementation

#### HAR Model (2D):
```python
class FrequencyConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        # Complex 2D filters
        if in_channels != out_channels:
            self.filters = nn.Parameter(
                torch.randn(out_channels, in_channels, kernel_size, kernel_size,
                           dtype=torch.complex64)
            )
        else:
            # Diagonal filters for same channels
            self.filters = nn.Parameter(
                torch.randn(out_channels, kernel_size, kernel_size,
                           dtype=torch.complex64)
            )

    def forward(self, inputs):
        # Shape: (B, C, H, W)
        if self.in_channels != self.out_channels:
            # Element-wise multiplication with broadcasting
            inputs_expanded = inputs.unsqueeze(1)  # (B, 1, in_C, H, W)
            filters_expanded = self.filters.unsqueeze(0)  # (1, out_C, in_C, H, W)
            freq_output = inputs_expanded * filters_expanded  # (B, out_C, in_C, H, W)
            freq_output = freq_output.sum(dim=2)  # (B, out_C, H, W)
        else:
            # Direct element-wise multiplication
            freq_output = inputs * self.filters  # (B, C, H, W)
        return freq_output
```

**Key Points**:
- **Element-wise multiplication** in frequency domain
- Filters are **2D spatial** (H×W) for each channel
- **Complex64** dtype (separate real/imag storage)

#### SFCW Model (1D):
```python
class FrequencyConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        # Separate real and imaginary parameters
        self.filters_real = nn.Parameter(torch.randn(out_channels, in_channels))
        self.filters_imag = nn.Parameter(torch.randn(out_channels, in_channels))

    def forward(self, inputs):
        # Shape: (B, C, L)
        complex_filters = torch.complex(self.filters_real, self.filters_imag)

        if self.in_channels != self.out_channels:
            # Matrix multiplication for channel transformation
            inputs_reshaped = inputs.permute(0, 2, 1)  # (B, L, in_C)
            output_reshaped = torch.matmul(inputs_reshaped, complex_filters.T)  # (B, L, out_C)
            freq_output = output_reshaped.permute(0, 2, 1)  # (B, out_C, L)
        else:
            # Diagonal scaling
            scaling_factors = torch.diag(complex_filters)
            freq_output = inputs * scaling_factors.unsqueeze(0).unsqueeze(-1)

        return freq_output
```

**Key Points**:
- **Matrix multiplication** for channel transformation
- Filters are **1D** (per-channel weights, no spatial extent)
- **Separate real/imag parameters** combined at runtime

---

## 4. Training Differences

### 4.1 Loss Function

#### HAR Model:
```python
# Classification task
criterion = nn.CrossEntropyLoss()

# Forward pass with abs() for complex outputs
outputs = model(inputs)
loss = criterion(torch.abs(outputs), labels)  # abs() converts to magnitude

# Prediction
_, predicted = torch.max(torch.abs(outputs), 1)
```

**Loss Type**: Cross-Entropy (classification)
**Output Processing**: Takes **absolute value** (magnitude) before loss

#### SFCW Model:
```python
# Denoising task (regression)
def complex_mse_loss(pred, target):
    # MSE over both real and imaginary parts
    mse = torch.mean((pred - target) ** 2)
    return mse

# Forward pass - no abs()
denoised = model(noisy)
loss = complex_mse_loss(denoised, clean)
```

**Loss Type**: Complex MSE (regression)
**Output Processing**: Direct comparison of **real and imaginary parts**

---

### 4.2 Optimizer Settings

| Setting | HAR Model | SFCW Model |
|---------|-----------|------------|
| **Optimizer** | SGD with momentum | Adam |
| **Learning Rate** | 1e-4 | 1e-4 (same) |
| **Weight Decay** | 0.001 | 1e-5 |
| **Momentum** | 0.9 | N/A (Adam) |
| **Scheduler** | None visible | ReduceLROnPlateau |

---

### 4.3 Early Stopping

#### HAR Model:
```python
early_stopping_patience = 10
best_val_loss = np.inf
patience_counter = 0

if avg_val_loss < best_val_loss:
    best_val_loss = avg_val_loss
    torch.save(model.state_dict(), './Saved_Model/HAR_log_1506RB4.pth')
    patience_counter = 0
else:
    patience_counter += 1

if patience_counter >= early_stopping_patience:
    print('Early stopping...')
    break
```

#### SFCW Model:
```python
# From trainer.py - same logic
early_stopping_patience = 10  # From config
best_val_loss = float('inf')
patience_counter = 0

if val_loss < self.best_val_loss:
    self.best_val_loss = val_loss
    self.save_checkpoint(epoch, is_best=True)
    patience_counter = 0
else:
    patience_counter += 1

if patience_counter >= self.config.early_stopping_patience:
    logger.info("Early stopping triggered")
    break
```

**Both use identical early stopping strategy!**

---

## 5. Critical Data Processing Differences

### 5.1 Normalization Philosophy

| Aspect | HAR (Z-score) | SFCW (Max-Abs) |
|--------|---------------|----------------|
| **Goal** | Standardize per-channel statistics | Scale magnitude to fixed range |
| **Formula** | `(x - μ) / σ` | `x / max(\|x\|)` |
| **Mean** | Shifted to 0 | Not centered |
| **Std** | Scaled to 1 | Scaled to [-1, 1] max |
| **Phase Impact** | Affects phase if mean ≠ 0 | **Phase preserved** |
| **Channel-wise** | Separate mean/std per channel | Single scale for all |

**Why the Difference?**
- **HAR**: RGB channels have different statistics → normalize independently
- **SFCW**: Real/imag must maintain phase relationship → scale together

---

### 5.2 When FFT is Applied

| Model | Normalization Timing | FFT Timing | Reason |
|-------|---------------------|------------|--------|
| **HAR** | **Before FFT** | Runtime (on-the-fly) | Normalize spatial features first |
| **SFCW** | **After loading** | Pre-processing (offline) | Already in frequency domain |

**HAR Pipeline**:
```
Image → Normalize → FFT → Model → Prediction
```

**SFCW Pipeline**:
```
Pre-FFT H5 File → Load → Normalize → Model → Denoised Signal
```

---

### 5.3 Batch vs Global Normalization

#### HAR Model:
```python
# GLOBAL normalization statistics
mean, std = compute_mean_std(train_loader)  # Computed once across entire dataset

# Applied consistently to train/val/test
transform = transforms.Normalize(mean=mean, std=std)
```

**Type**: Global statistics across full training set

#### SFCW Model:
```python
# GLOBAL scale factor from training set
train_dataset = SFCWDataset(split='train', scale_factor=None)  # Compute scale
scale_factor = train_dataset.scale_factor

# Applied to val/test with same scale
val_dataset = SFCWDataset(split='val', scale_factor=scale_factor)  # Reuse scale
test_dataset = SFCWDataset(split='test', scale_factor=scale_factor)  # Reuse scale
```

**Type**: Global scale factor from training set, **consistently applied to val/test**

**Both use training set statistics for all splits! This is correct practice.**

---

## 6. Summary of Key Differences

### Data Processing:

1. **Input Type**:
   - HAR: RGB images (spatial domain) → FFT to frequency
   - SFCW: Pre-computed frequency domain signals (H5 files)

2. **Normalization**:
   - HAR: Z-score (mean=0, std=1) per RGB channel, **before** FFT
   - SFCW: Max-abs scaling to [-1, 1], **after** loading, preserves phase

3. **FFT Application**:
   - HAR: On-the-fly 2D FFT during data loading (with fftshift)
   - SFCW: Pre-applied 1D FFT, stored as real/imag pairs

4. **Augmentation**:
   - HAR: Image augmentations (if any) before FFT
   - SFCW: Pre-generated augmentation configs ('original', 'aug1', etc.)

### Model Architecture:

5. **Structure**:
   - HAR: Encoder (classification) with aggressive pooling, ends in FC layer
   - SFCW: Encoder-Decoder (denoising) with symmetric channels, fully convolutional

6. **Convolution**:
   - HAR: 2D element-wise multiplication in frequency domain (H×W filters)
   - SFCW: 1D matrix multiplication for channel transformation

7. **Output**:
   - HAR: Class logits (6 classes), uses `abs()` for magnitude
   - SFCW: Denoised signal (same shape as input), preserves complex values

### Training:

8. **Loss**:
   - HAR: Cross-Entropy (classification)
   - SFCW: Complex MSE (regression)

9. **Optimizer**:
   - HAR: SGD with momentum
   - SFCW: Adam

---

## 7. Recommendations for Your SFCW Model

Based on the HAR comparison, your current SFCW implementation is **appropriate** for radar denoising:

### ✅ What You're Doing Right:

1. **Max-abs normalization** preserves phase (critical for radar)
2. **Pre-computed FFT** saves computation time
3. **Encoder-decoder structure** suitable for denoising
4. **Complex MSE loss** treats real/imag equally
5. **Global scale factor** from training set ensures consistency

### 💡 Potential Improvements (Optional):

1. **Consider Percentile-based Normalization**:
   ```python
   # Instead of max, use 99th percentile for robustness to outliers
   scale_factor = torch.quantile(torch.abs(tensor), 0.99)
   ```

2. **Data Augmentation in Frequency Domain**:
   - Frequency masking (like SpecAugment)
   - Phase shifts
   - Small magnitude perturbations

3. **Batch Normalization Alternative**:
   - HAR uses InstanceNorm (per-sample)
   - You could experiment with BatchNorm for more stable statistics

4. **Learning Rate Scheduler**:
   - HAR doesn't use one, but you have ReduceLROnPlateau
   - This is **better** than HAR's approach!

---

## 8. Conclusion

Your SFCW model's data processing is **fundamentally sound** and well-suited for radar denoising:

- **Different normalization** (max-abs vs z-score) is **correct** because:
  - Radar signals need phase preservation
  - You work in frequency domain already
  - Magnitude scaling is sufficient for training stability

- **Pre-computed FFT** is an **optimization** that:
  - Saves computation during training
  - Ensures consistent preprocessing
  - Allows offline quality control

- **Architecture differences** reflect different tasks:
  - HAR: Feature extraction → classification
  - SFCW: Signal reconstruction → denoising

**Your current implementation follows best practices for frequency-domain signal processing!** The differences from HAR are intentional and appropriate for the radar denoising task.
