# Energy-Driven Variational Neural Operators for High-Dimensional Nonlinear PDEs and Spatiotemporal Dynamics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Datasets-orange)](https://huggingface.co/datasets/XiaoYyyu/VINO-Extension-3D-Data)



## Abstract

Physics-informed neural operators trained via strong-form residual minimization often struggle with high-dimensional nonlinear partial differential equations and spatiotemporal dynamics due to numerical instability in high-order derivatives. To address this, we extend the **[Variational Physics-Informed Neural Operator (VINO)](https://github.com/eshaghi-ms/vino)** framework to 3D complex nonlinear systems. 

By directly minimizing the integral energy functional of the governing equations, our unsupervised approach fundamentally reduces the required order of differentiation. We incorporate analytical hard constraints via smooth distance functions to strictly confine the optimization search space to admissible Sobolev spaces, guaranteeing exact satisfaction of boundary and initial conditions. Our methodology is validated across three challenging benchmarks: the **3D p-Laplacian Equation**, the **3D Semilinear Elliptic Equation**, and the **3D Semilinear Wave Equation**, demonstrating superior predictive accuracy, optimization efficiency, and robust zero-shot generalization without artificial penalty parameters.

## Repository Structure

The codebase is modularized into three independent PDE settings. Each directory contains its own data generation pipeline, utility components, and training engines for both strong-form residual (PINO) and energy-driven (VINO) optimization.

```text
VINO-Extension-3D/
├── p_Laplacian/
│   ├── data_generation/      # FEniCS Ground Truth solver & GRF generation
│   ├── utils/                # 3D FNO architecture & LpLoss metrics
│   ├── train_pino.py
│   └── train_vino.py
├── Semilinear_Elliptic/
│   ├── data_generation/
│   ├── utils/
│   ├── train_pino.py
│   └── train_vino.py
├── Wave_Equation/
│   ├── utils/                # Spatiotemporal FNO & RK4 Pseudo-spectral solver
│   ├── train_pino.py
│   └── train_vino.py
├── environment.yml
├── requirements.txt
└── README.md
```

## Datasets and Weights

Due to the large size of the generated 64-resolution datasets, the corresponding ground-truth solutions, and the optimal weight files obtained after training, they are hosted externally on Hugging Face.

🤗 **[Download Data and Weights from Hugging Face](https://huggingface.co/datasets/XiaoYyyu/VINO-Extension-3D-Data)**


**1. Datasets (`.npz` files)**
Place the data into their respective local `data/` folders. 
*(Note: The Semilinear Wave Equation generates data on-the-fly via an internal RK4 solver and does not require downloaded `.npz` datasets).*

**2. Weights (`.pth` files)**
Place the weights into their respective local `results/` folders.

## Environment Setup

1. **Create and activate the Conda environment:**
```bash
conda env create -f environment.yml
conda activate VINO_3D
```

2. **Install additional Python dependencies:**
```bash
pip install -r requirements.txt
```

3. **Install PyTorch:**
*Note: Please install the PyTorch version that matches your CUDA toolkit. For example, for CUDA 11.8:*
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Model Training

Each PDE can be trained independently. 

**Example: Training the 3D p-Laplacian Equation**
```bash
cd p_Laplacian/

# (Optional) Generate datasets if not downloading from Hugging Face
cd data_generation/
python generate_f_smooth.py
python solve_u.py
cd ..

# Train baseline PINO
python train_pino.py

# Train proposed VINO
python train_vino.py
```

*Note for Wave Equation:* The Semilinear Wave Equation utilizes an on-the-fly RK4 Pseudo-spectral solver for data generation. Simply run `python train_vino.py` and the curriculum learning alongside temporal generation will begin automatically.

## Citation

If you find this repository or our extension of the VINO framework to 3D complex and spatiotemporal PDEs useful in your research, please consider citing our paper:

```bibtex
@article{yu2026energy,
  title={Energy-Driven Variational Neural Operators for High-Dimensional Nonlinear PDEs and Spatiotemporal Dynamics},
  author={Yu, Liwen and Zhong, Yuchen and Chen, Huajie},
  journal={Under Review},
  year={2026}
}
```

## Acknowledgements

This repository is built upon the foundational **Variational Physics-Informed Neural Operator (VINO)** framework. We express our profound gratitude to the original authors for their pioneering work and open-source contribution.

For the original 1D/2D implementations and the foundational theory of VINO, please refer to the original repository:
* **Original GitHub Repository:** [eshaghi-ms/vino](https://github.com/eshaghi-ms/vino)

## License

This project is licensed under the MIT License.