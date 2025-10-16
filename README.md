# Audio Classification Using Homomorphic Encryption

Privacy-preserving audio classification system using Convolutional Neural Networks (CNN) with CKKS homomorphic encryption. Based on the paper "A Novel Polynomial Activation for Audio Classification Using Homomorphic Encryption" (IEEE Access 2025).

## Overview

This project implements secure audio classification that allows:
- Training and inference on **encrypted audio data**
- Privacy preservation using **CKKS homomorphic encryption**
- Polynomial activation functions compatible with encrypted computation
- Support for multiple datasets: **audioMNIST** and **Musical Instruments**

**Note**: You must download those datasets on your own
## Features

-  **CKKS Homomorphic Encryption** - Train and classify on encrypted data
-  **Polynomial Activations** - for CKKS compatibility
-  **MFCC Feature Extraction** - Standard audio preprocessing
-  **Multiple Datasets** - AudioMNIST (30K samples) and Musical Instruments (300 samples)
-  **High Accuracy** - 95%+ on audioMNIST plaintext, ~93-95% encrypted

## Project Structure
```
├── src/
│   ├── activations.py           # Polynomial activation functions
│   ├── encryption.py            # CKKS encryption wrapper
│   ├── preprocessing.py         # Audio feature extraction
│   ├── model.py                 # CNN architecture
│   ├── utils.py                 # Metrics and utilities
│   └── train.py                 # Main training script
├── data/                        # Your data should be saved here
├── coefficients/                # Pre-computed polynomial coefficients
│   ├── relu_deg5_interval-5to5.json
│   ├── sigmoid_deg5_interval-5to5.json
│   └── summary.json
├── models/                      # Saved model checkpoints
│   ├── audiomnist_plaintext.pt
│   ├── audiomnist_encrypted.pt
│   └── *_history.json
├── main.py                      # Main execution
├── requirements.txt             # Python dependencies
└── README.md                    
```

## Installation

### Setup
```bash
# Clone repository
git clone 

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Download and Process AudioMNIST Dataset
```bash
# Download and process audioMNIST (~1.5GB)
python src/preprocessing.py
```

This creates:
- `data/processed/audiomnist_features.npy` - MFCC features (N, 10, 4)
- `data/processed/audiomnist_labels.npy` - Labels (N,)
- `data/processed/audiomnist_metadata.json` - Dataset info

### 2. Process Musical Instruments Dataset (Optional)

If you have the musical instruments dataset in `data/musical/`:
```bash
python src/preprocessing.py     #Uncomment the top-part in the file
```

### 3. Train Models

**Plaintext Training (Baseline):**
```bash
python main.py --dataset audiomnist
```

**Encrypted Training (CKKS):**
```bash
python main.py --dataset audiomnist --encrypted
```

## Configuration

Edit `src/config.yaml` to modify:
```yaml
model:
  hidden: 64           # Hidden layer size
  num_classes: 10      # Output classes

training:
  epochs: 100          # Training epochs
  batch_size: 32       # Batch size
  learning_rate: 0.001 # Learning rate

ckks:
  poly_modulus_degree: 8192              # CKKS polynomial degree
  coeff_mod_bit_sizes: [60, 40, 40, 60]  # Coefficient modulus chain
  scale_bits: 40                         # Scaling factor (2^40)
```

## Citation

If you use this code, please cite:
```bibtex
@article{nguyen2025novel,
  title={A Novel Polynomial Activation for Audio Classification Using Homomorphic Encryption},
  author={Nguyen, Linh and Phan, Quoc Bao and Zhang, Lan and Nguyen, Tuy Tan},
  journal={IEEE Access},
  volume={13},
  pages={87834--87847},
  year={2025},
  publisher={IEEE}
}
```

## References

- [TenSEAL](https://github.com/OpenMined/TenSEAL) - CKKS implementation
- [AudioMNIST](https://github.com/soerenab/AudioMNIST) - Dataset
- [CKKS Paper](https://eprint.iacr.org/2016/421) - Cheon-Kim-Kim-Song scheme
- [IEEE Access Paper](https://ieeexplore.ieee.org/document/11006737) - Original paper

## License

MIT License - See LICENSE file for details