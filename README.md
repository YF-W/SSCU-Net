<div align="center">

# SSCU-Net

**Official implementation of “Flattened and simplified SSCU-Net: exploring the convolution potential for medical image segmentation.”**

[![Paper](https://img.shields.io/badge/Paper-0969DA?style=flat-square&logo=doi&logoColor=white)](https://doi.org/10.1007/s11227-024-06357-6)
[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MIT License](https://img.shields.io/badge/MIT_License-3DA639?style=flat-square&logo=opensourceinitiative&logoColor=white)](LICENSE)

</div>

## Overview

SSCU-Net (Shallow Super Convolution U-shaped Net) is a lightweight network for medical image segmentation built on a flattened, minimalist design. Compared with traditional four-layer U-shaped networks, it has a simplified two-layer structure. The Super Convolution Block (SC-Block) extracts features through five parallel branches to compensate for the insufficient semantic feature extraction of the shallow architecture. The Spatial Convolution Path (SC-Path), Feature Enhanced Downsample (FED) and Feature Resolution Upsample (FRU) facilitate the transfer of critical semantic information between encoding and decoding and across layers.

The repository provides the model definitions of SSCU-Net and of the networks compared in the experiments of the paper. Training code is not included.

## Architecture

![SSCU-Net architecture](https://github.com/YF-W/SSCU-Net/assets/66008255/365b318b-89f4-4c65-82fe-9e09b64b2d95)

## Key Components

| Paper | File | Class |
| --- | --- | --- |
| SC-Block | `Module/SuperConvBlock.py` | `SuperConvBlock` |
| SC-Path | `Module/DirectionalConvPath.py` | `DirectionalConvPath` |
| FED | `Module/DownSample.py` | `DownSample` |
| FRU | `Module/UpSample.py` | `UpSample` |
| Transition module | `Module/Transition.py` | `Transition` |

`ConvBlock.py` provides the standard, dilated and depthwise separable convolution units of the SC-Block and SC-Path. `DirectionalConvLayer.py` and `DirectionalConvBlock.py` implement the vertical and horizontal spatial convolutions of the SC-Path.

## Experiment Models

The `Ablation Model/` directory holds the networks compared in Sect. 4.3 and Sect. 5.2 of the paper. Each of its two directories carries its own `Module/` copy.

### Depth Ablation

| Network | Paper | File |
| --- | --- | --- |
| SSCU-Net-1-layer | Sect. 4.3.1 | `SSCU_Net_1layer.py` |
| SSCU-Net-2-layer | Sect. 4.3.1 | `SSCU_Net_2layer.py` |
| SSCU-Net-3-layer | Sect. 4.3.1 | `SSCU_Net_3layer.py` |
| SSCU-Net-4-layer | Sect. 4.3.1 | `SSCU_Net_4layer.py` |

SSCU-Net-2-layer is the same network as `SSCU-Net/SSCU_Net.py`. The `Module/` copy in this directory adds a stride argument to `DownSample` and `UpSample`.

### Module Ablation

| Network | Paper | File |
| --- | --- | --- |
| Baseline | Sect. 4.3.2 | `Baseline.py` |
| Baseline + SC-Block | Sect. 4.3.2 | `SSCU_Net_2layer_OnlyBlock.py` |
| Baseline + SC-Path | Sect. 4.3.2 | `SSCU_Net_2layer_OnlyPath.py` |
| Baseline + FED & FRU | Sect. 4.3.2 | `SSCU_Net_2layer_OnlySample.py` |
| Baseline + UpwardFusionModule | Sect. 4.3.2 | `SSCU_Net_2layer_OnlyIntegration.py` |
| U-Net + SCB | Sect. 5.2 | `U_Net_SCB.py` |

The `Module/` copy in this directory adds the `DoubleConv` block of the baseline.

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

## Model Usage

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

## Environment

The experiments in the paper used Python 3.9.13, PyTorch 1.13.0 and CUDA 11.7. `U_Net_SCB.py` also uses torchvision.

## Citation

Y. Wang, Y. Xu, X. Yu, and R. Feng, “Flattened and simplified SSCU-Net: exploring the convolution potential for medical image segmentation,” *The Journal of Supercomputing*, vol. 80, no. 16, pp. 23471–23518, 2024.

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

## License

This project is available under the [MIT License](LICENSE).
