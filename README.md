<div align="center">

# SSCU-Net

**Flattened and simplified SSCU-Net: exploring the convolution potential for medical image segmentation**

Yuefei Wang, Yuquan Xu, Xi Yu, Ronghui Feng

*The Journal of Supercomputing*, 2024

[![Paper](https://img.shields.io/badge/Paper-0969DA?style=flat-square&logo=doi&logoColor=white)](https://doi.org/10.1007/s11227-024-06357-6)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MIT License](https://img.shields.io/badge/MIT_License-3DA639?style=flat-square&logo=opensourceinitiative&logoColor=white)](LICENSE)

</div>

## Overview

This repository is the official PyTorch implementation of SSCU-Net (Shallow Super Convolution U-shaped Net), a lightweight network for medical image segmentation built on a flattened, minimalist design. Compared with traditional four-layer U-shaped networks, SSCU-Net has a simplified two-layer structure.

The repository provides the model definitions of SSCU-Net and of the networks compared in the experiments of the paper. Training code is not included.

## Method

![SSCU-Net architecture](https://github.com/YF-W/SSCU-Net/assets/66008255/365b318b-89f4-4c65-82fe-9e09b64b2d95)

The Super Convolution Block (SC-Block) extracts features through five parallel branches to compensate for the insufficient semantic feature extraction of the shallow architecture. The Spatial Convolution Path (SC-Path), Feature Enhanced Downsample (FED) and Feature Resolution Upsample (FRU) facilitate the transfer of critical semantic information between encoding and decoding and across layers.

| Paper | File | Code |
| --- | --- | --- |
| SSCU-Net | `SSCU-Net/SSCU_Net.py` | `SSCUNET` |
| SC-Block | `SSCU-Net/Module/SuperConvBlock.py` | `SuperConvBlock` |
| SC-Path | `SSCU-Net/Module/DirectionalConvPath.py` | `DirectionalConvPath` |
| FED | `SSCU-Net/Module/DownSample.py` | `DownSample` |
| FRU | `SSCU-Net/Module/UpSample.py` | `UpSample` |
| Transition module | `SSCU-Net/Module/Transition.py` | `Transition` |

`ConvBlock.py` provides the standard, dilated and depthwise separable convolution units of the SC-Block and SC-Path. `DirectionalConvLayer.py` and `DirectionalConvBlock.py` implement the vertical and horizontal spatial convolutions of the SC-Path.

## Experiment Models

### Depth Ablation

Sect. 4.3.1 of the paper compares SSCU-Net at four depths. The networks are in `Ablation Model/Depth Ablation/`, and SSCU-Net-2-layer is the same network as `SSCU-Net/SSCU_Net.py`.

| Network | File |
| --- | --- |
| SSCU-Net-1-layer | `SSCU_Net_1layer.py` |
| SSCU-Net-2-layer | `SSCU_Net_2layer.py` |
| SSCU-Net-3-layer | `SSCU_Net_3layer.py` |
| SSCU-Net-4-layer | `SSCU_Net_4layer.py` |

### Module Ablation

Sect. 4.3.2 of the paper introduces each module of SSCU-Net into a two-layer baseline one at a time. The networks are in `Ablation Model/Module Ablation/`.

| Network | File |
| --- | --- |
| Baseline | `Baseline.py` |
| Baseline + SC-Block | `SSCU_Net_2layer_OnlyBlock.py` |
| Baseline + SC-Path | `SSCU_Net_2layer_OnlyPath.py` |
| Baseline + FED & FRU | `SSCU_Net_2layer_OnlySample.py` |
| Baseline + UpwardFusionModule | `SSCU_Net_2layer_OnlyIntegration.py` |

### Portability

Sect. 5.2 of the paper replaces the dual convolution modules of U-Net with SC-Blocks. The network is in `Ablation Model/Module Ablation/`.

| Network | File |
| --- | --- |
| U-Net + SCB | `U_Net_SCB.py` |

## Repository Structure

```text
SSCU-Net/
├── README.md
├── LICENSE
├── CITATION.cff
├── SSCU-Net/
│   ├── SSCU_Net.py
│   └── Module/
│       ├── ConvBlock.py
│       ├── DirectionalConvBlock.py
│       ├── DirectionalConvLayer.py
│       ├── DirectionalConvPath.py
│       ├── DownSample.py
│       ├── SuperConvBlock.py
│       ├── Transition.py
│       └── UpSample.py
└── Ablation Model/
    ├── Depth Ablation/
    │   ├── SSCU_Net_1layer.py
    │   ├── SSCU_Net_2layer.py
    │   ├── SSCU_Net_3layer.py
    │   ├── SSCU_Net_4layer.py
    │   └── Module/
    └── Module Ablation/
        ├── Baseline.py
        ├── SSCU_Net_2layer_OnlyBlock.py
        ├── SSCU_Net_2layer_OnlyIntegration.py
        ├── SSCU_Net_2layer_OnlyPath.py
        ├── SSCU_Net_2layer_OnlySample.py
        ├── U_Net_SCB.py
        └── Module/
```

Each experiment directory carries its own `Module/` copy. The copy for the depth ablation adds a stride argument to `DownSample` and `UpSample`, and the copy for the module ablation adds the `DoubleConv` block of the baseline.

## Requirements

The experiments in the paper used Python 3.9.13, PyTorch 1.13.0 and CUDA 11.7. `U_Net_SCB.py` also uses torchvision.

## Usage

Run from the `SSCU-Net/` directory:

```python
from SSCU_Net import SSCUNET

model = SSCUNET(
    in_channels=3,
    out_channels=1,
    channels=32,
)
```

The experiment models are imported the same way from their own directories. The depth ablation files expose `SSCUNET`, the module ablation files expose `NET`, and `U_Net_SCB.py` exposes `UNET`.

## Experimental Settings

The paper evaluates SSCU-Net on five public datasets: the Kaggle skin lesion dataset, the seborrheic keratosis subset of ISIC 2017, CVC-ClinicDB from MICCAI 2015, the 2018 Data Science Bowl, and DRIVE. All models are trained with five-fold cross-validation for 100 epochs per fold. Images are resized to 224 x 224, and training uses a batch size of 4, Adam with an initial learning rate of 1e-4, ReduceLROnPlateau, BCEWithLogitsLoss, automatic mixed precision, and mirroring and rotation augmentation.

## License

This project is available under the [MIT License](LICENSE).

## Citation

If you use this code, please cite:

```bibtex
@article{wang2024sscu,
  title   = {Flattened and simplified SSCU-Net: exploring the convolution potential for medical image segmentation},
  author  = {Wang, Yuefei and Xu, Yuquan and Yu, Xi and Feng, Ronghui},
  journal = {The Journal of Supercomputing},
  volume  = {80},
  number  = {16},
  pages   = {23471--23518},
  year    = {2024},
  doi     = {10.1007/s11227-024-06357-6}
}
```
