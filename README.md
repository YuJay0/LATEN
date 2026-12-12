# LATEN forward model

`mpp.py` implements the differentiable transfer-matrix model and hard masking with the straight-through estimator. The model and network configuration are described in Supplemental Secs. S1–S3.

## Installation

Tested with Python 3.11, PyTorch 2.8 and SciPy 1.16.

```bash
python -m pip install -r requirements.txt
```

## Inputs

Each layer is specified as `(sigma, t, d, H)`, where `sigma` is the perforation fraction and all lengths are in metres. Layers are ordered from the incident face to the rigid backing. Frequencies are in Hz and angles in radians. The default device is CPU.
