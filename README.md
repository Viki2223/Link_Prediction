 TriHetGCN — Link Prediction

**TriHetGCN** (Triadic Closure — Heterogeneity — Harmony Graph Convolutional Network)  
Implementation for link prediction on citation / small synthetic graphs with training, evaluation, and visualization utilities.

> ⚠️ NOTE: This repository contains the TriHetGCN implementation and supporting utilities. It does **not** include multiple separate baseline model implementations. If you wish to compare with additional baselines (GCN, GAT, GraphSAGE, etc.), please add them to `model/` or update the `models` configuration.

---

## Table of Contents
- [Project overview](#project-overview)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [Training](#training)
  - [Evaluation](#evaluation)
  - [Visualization](#visualization)
- [Configuration](#configuration)
- [Expected outputs / Results](#expected-outputs--results)
- [Extending the repo / Adding baselines](#extending-the-repo--adding-baselines)
- [Contributing](#contributing)
- [License](#license)
- [Contact / Acknowledgements](#contact--acknowledgements)

---

## Project overview
TriHetGCN augments a Graph Convolutional Network with triadic closure signals and degree-heterogeneity-aware components to improve link prediction. This repo provides an end-to-end pipeline to:
- prepare graph datasets (Cora / CiteSeer / PubMed or your own),
- train TriHetGCN,
- evaluate link-prediction performance (AUC, F1, Accuracy),
- visualize predicted edges and anchor nodes.

---

## Repository structure
project_root/
│
├── data/ # dataset loader / preprocessing scripts
├── Datasets/ # (optional) raw datasets (Cora, CiteSeer, PubMed)
├── features/ # feature engineering / transformations
├── model/ # TriHetGCN implementation (+ any baseline models if present)
│ ├── trihetgcn.py
│ └── utils_model.py
├── shared/ # common utilities (metrics, sampling, train/eval helpers)
├── experiments/ # saved runs / checkpoints / logs
├── visualization/ # plotting and graph-visualization scripts
├── main.py # CLI entrypoint (train / eval / visualize)
├── requirements.txt # python dependencies
└── README.md

yaml
Copy code

> If your actual folder names differ, update this section to match.

---

## Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/trihetgcn_comparison.git
cd trihetgcn_comparison
Create and activate a virtual environment:

bash
Copy code
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1
Install dependencies:

bash
Copy code
pip install -r requirements.txt
Typical packages: torch, torch_geometric (or dgl if used), numpy, scikit-learn, networkx, matplotlib, tqdm. Confirm versions in requirements.txt.

Usage
Basic CLI
main.py supports training, evaluation and visualization modes. Examples below assume main.py uses flags --mode, --model, and --dataset.

Train TriHetGCN
bash
Copy code
python main.py --mode train --model TriHetGCN --dataset Cora --epochs 200 --batch-size 32
Evaluate (compute AUC / F1)
bash
Copy code
python main.py --mode eval --model TriHetGCN --dataset Cora --checkpoint experiments/trihetgcn_cora.pth
Visualize predicted edges
bash
Copy code
python main.py --mode visualize --model TriHetGCN --dataset Cora --output visuals/trihetgcn_cora.png
If your main.py CLI uses different flag names, replace the flags accordingly.

Configuration
config.yaml or args inside main.py should cover:

dataset path & split ratios

model hyperparameters (hidden dims, dropout, learning rate)

sampling / negative-edge sampling strategy for link prediction

logging / checkpoint paths

Example (placeholder):

yaml
Copy code
dataset:
  name: Cora
  path: ./Datasets/Cora

model:
  name: TriHetGCN
  hidden_dim: 64
  dropout: 0.5
  lr: 0.001

training:
  epochs: 200
  batch_size: 32
  weight_decay: 5e-4
Expected outputs / Results
Add final metrics and plots here after you run experiments. Example table (replace with your numbers):

Model	Dataset	AUC	F1
TriHetGCN	Cora	0.91	0.78

Include example saved checkpoints under experiments/ and example visualizations (predicted edges) under visualization/.

Extending the repo / Adding baselines
This repo currently focuses on TriHetGCN. To add baseline models:

Implement baseline model file in model/ (e.g., gcn_baseline.py).

Register the model in main.py (model factory).

Add any model-specific training/eval hyperparameters in the config.

Re-run training/evaluation and add resulting metrics to the Results section.

If you want, I can prepare template baseline implementations (GCN, GAT, GraphSAGE) that integrate with the current pipeline — tell me which one(s) you'd like.

Contributing
Create an issue for larger changes.

Fork the repo, create a feature branch, implement changes, and open a PR.

Follow existing code style and include tests or example runs where appropriate.

License
This project is released under the MIT License. See LICENSE for details.

Contact / Acknowledgements
Author: Your Name — your.email@example.com

Based on the TriHetGCN paper: Triadic Closure-Heterogeneity-Harmony GCN for Link Prediction

Datasets: Cora, CiteSeer, PubMed (sourced from PyTorch Geometric / public repositories)
