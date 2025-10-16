# Emotion-Cause Pair Extraction (ECPE) Experiments

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10.1+-ee4c2c.svg)](https://pytorch.org/)

A comprehensive PyTorch implementation of various neural models for the **Emotion-Cause Pair Extraction (ECPE)** task in Natural Language Processing. This repository contains implementations of state-of-the-art models, datasets, and utilities for conducting experiments on emotion-cause pair extraction.

## 📋 Table of Contents

- [About ECPE](#about-ecpe)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Models Implemented](#models-implemented)
- [Datasets](#datasets)
- [Experiments](#experiments)
- [Citation](#citation)
- [License](#license)

## 🎯 About ECPE

**Emotion-Cause Pair Extraction (ECPE)** is a natural language processing task that aims to extract both emotion clauses and their corresponding cause clauses from text documents, and pair them appropriately. Unlike traditional emotion cause extraction, ECPE jointly extracts emotions and their causes without requiring emotion annotations as input.

The task was introduced in the ACL 2019 paper: *"Emotion-Cause Pair Extraction: A New Task to Emotion Analysis in Texts"* by Rui Xia and Zixiang Ding.

### Example

Given the document:
> *"That day Jobs walked into the lobby of the video game manufacturer Atari and told the personnel director, who was startled by his unkempt hair and attire, that he wouldn't leave until they gave him a job."*

ECPE identifies:
- **Emotion**: "was startled by" (clause 2, emotion: surprise)
- **Cause**: "his unkempt hair and attire" (clause 2)
- **Pair**: (2, 2) - emotion in clause 2 is caused by content in clause 2

## ✨ Features

- **Multiple Model Implementations**: Ready-to-use implementations of state-of-the-art ECPE models
- **Bilingual Datasets**: Support for both Chinese and English datasets with pre-trained word embeddings
- **Flexible DataLoaders**: PyTorch DataLoaders with custom feature extractors for various model architectures
- **Cross-Validation**: Built-in support for k-fold cross-validation (10-12 folds)
- **Modular Architecture**: Clean, modular code structure for easy extension and experimentation
- **Jupyter Notebooks**: Interactive notebooks for training and evaluation
- **Pre-computed Pair Data**: Ground truth and prediction pair data for various approaches

## 📁 Project Structure

```
ecpe_experiments/
├── data/                          # Dataset files
│   ├── cn/                        # Chinese dataset
│   │   ├── all_data_pair.txt     # Main data file
│   │   ├── clause_keywords.txt   # Vocabulary keywords
│   │   ├── cv_folds.json         # Cross-validation splits
│   │   └── w2v_200.txt           # 200-dim word embeddings
│   ├── en/                        # English dataset
│   │   └── [same structure as cn/]
│   └── README.md                  # Dataset documentation
│
├── models/                        # Neural model implementations
│   ├── base.py                   # Base BiLSTM classifier
│   ├── components.py             # Reusable neural components (encoders, attention)
│   ├── e2e.py                    # End-to-end joint model
│   ├── e2e_old.py                # Legacy E2E implementation
│   ├── losses.py                 # Custom loss functions
│   ├── multitask.py              # Multi-task learning models
│   ├── pair.py                   # Pair classification models (ECPE, DQAN)
│   └── trainers.py               # Training utilities
│
├── src/                           # Core utilities and data processing
│   ├── data.py                   # Data loading and parsing
│   ├── dataloader.py             # PyTorch DataLoader factory
│   ├── doc_features.py           # Document-level feature extraction
│   ├── pair_features.py          # Pair-level feature extraction
│   ├── metrics.py                # Evaluation metrics
│   ├── utils.py                  # General utilities
│   ├── padding.py                # Padding utilities
│   └── dynamic_pad.py            # Dynamic padding strategies
│
├── pair_data/                     # Preprocessed pair data
│   ├── ground_truth/             # Gold standard pairs
│   ├── independent/              # Independent model predictions
│   ├── interactive_ce/           # Cause extraction interactive approach
│   └── interactive_ec/           # Emotion-cause interactive approach
│
├── papers/                        # Reference papers (PDFs)
│   ├── ecpe.pdf                  # Original ECPE paper
│   ├── dqan.pdf                  # DQAN paper
│   └── e2e.pdf                   # End-to-end model paper
│
├── *.ipynb                        # Jupyter notebooks for experiments
│   ├── ecpe_clf.ipynb            # ECPE classifier experiments
│   ├── dqan_pair.ipynb           # DQAN pair model experiments
│   └── e2e_joint.ipynb           # End-to-end joint model experiments
│
├── requirements.txt               # Python dependencies
├── setup.py                      # Package setup file
├── LICENSE                       # MIT License
└── README.md                     # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.7 or higher
- PyTorch 1.10.1 or higher
- NumPy 1.21.2 or higher

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ecpe_experiments.git
   cd ecpe_experiments
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install the package** (optional, for using as a library)
   ```bash
   pip install -e .
   ```

## 💻 Usage

### Loading Data

```python
import os
from src.data import load_data

# Specify language and data directory
LANG = 'en'  # 'en' for English or 'cn' for Chinese
DATA_DIR = './data/'

# Load data
path_to_data = os.path.join(DATA_DIR, LANG, 'all_data_pair.txt')
docs = load_data(path_to_data)

# Each doc is a dictionary with doc_id, pairs, and sentences
print(docs[0])
```

### Creating DataLoaders

```python
from src.dataloader import EcpeDataloaderFactory

# Initialize factory
LANG = 'en'
FOLD_ID = 1  # Cross-validation fold (1-10 or 1-12 depending on dataset)
DATA_DIR = './data/'

dataloader_factory = EcpeDataloaderFactory(LANG, DATA_DIR)

# Create document-level dataloaders (for independent emotion/cause classification)
train_loader, test_loader = dataloader_factory.build_doc_dataloader(
    FOLD_ID=FOLD_ID,
    max_sen_len=30,
    max_doc_len=30,
    batch_size=32
)

# Or create pair-level dataloaders (for pair classification)
# For original ECPE model
train_loader, test_loader = dataloader_factory.build_pair_dataloader_ecpe(FOLD_ID)

# For DQAN model
train_loader, test_loader = dataloader_factory.build_pair_dataloader_dqan(FOLD_ID)

# For E2E model
train_loader, test_loader = dataloader_factory.build_pair_dataloader_e2e(FOLD_ID)
```

### Training a Model

```python
import torch
from models.pair import EcpePairClassifier
from models.trainers import train_model

# Load word embeddings
emb_matrix = ...  # Load from w2v_200.txt

# Initialize model
model = EcpePairClassifier(
    emb_matrix=emb_matrix,
    s_lstm_dim=32,
    embedding_dim_pos=50,
    p_dropout=0.2
)

# Train model
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(num_epochs):
    for batch in train_loader:
        x, sent_lens, dists, y = batch
        
        # Forward pass
        h_out = model(x, sent_lens, dists)
        loss = model.loss(h_out, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### Running Experiments

Use the provided Jupyter notebooks for complete experiment workflows:

```bash
jupyter notebook ecpe_clf.ipynb      # ECPE classifier experiments
jupyter notebook dqan_pair.ipynb     # DQAN model experiments
jupyter notebook e2e_joint.ipynb     # End-to-end model experiments
```

## 🧠 Models Implemented

### 1. Hierarchical BiLSTM Classifier (`models/base.py`)
- Base model for independent emotion and cause extraction
- Hierarchical architecture: sentence-level + document-level encoding
- Uses attention mechanism for sentence representation

### 2. ECPE Pair Classifier (`models/pair.py`)
- Implementation of the original ECPE model (Xia & Ding, ACL 2019)
- Encodes clause pairs and predicts emotion-cause relationships
- Includes positional embeddings for relative clause distance

### 3. DQAN (Dual-Questioning Attention Network) (`models/pair.py`)
- Implementation from "A Dual-Questioning Attention Network for Emotion-Cause Pair Extraction"
- Uses multi-head attention for modeling pair interactions
- Context-aware representations

### 4. End-to-End Joint Model (`models/e2e.py`)
- Joint extraction and pairing in a single model
- From "An End-to-End Network for Emotion-Cause Pair Extraction"
- Simultaneous emotion extraction, cause extraction, and pair prediction

### 5. Multi-task Models (`models/multitask.py`)
- Multi-task learning approaches combining different objectives
- Shared representations with task-specific heads

## 📊 Datasets

### Chinese Dataset
- Source: Xia & Ding (ACL 2019)
- Location: `data/cn/`
- Size: ~2,000 documents
- Cross-validation: 10 folds

### English Dataset
- Source: Singh et al.
- Location: `data/en/`
- Size: ~1,900 documents
- Cross-validation: 10 folds

### Data Format

Each dataset includes:
- `all_data_pair.txt`: Main data file with documents, clauses, and emotion-cause pairs
- `clause_keywords.txt`: Vocabulary for word embeddings
- `w2v_200.txt`: Pre-trained 200-dimensional word vectors
- `cv_folds.json`: Train/test splits for k-fold cross-validation

For detailed data format documentation, see [`data/README.md`](data/README.md).

## 🔬 Experiments

The repository includes several pre-configured experiment notebooks:

1. **`ecpe_clf.ipynb`**: Basic ECPE classifier training and evaluation
2. **`dqan_pair.ipynb`**: DQAN model experiments with attention visualization
3. **`e2e_joint.ipynb`**: End-to-end joint model training

Each notebook includes:
- Data loading and preprocessing
- Model initialization
- Training loop
- Evaluation on test set
- Metrics computation (Precision, Recall, F1)

## 📖 Citation

If you use this code or datasets in your research, please cite the relevant papers:

**Original ECPE Task:**
```bibtex
@inproceedings{xia-ding-2019-emotion,
    title = "Emotion-Cause Pair Extraction: A New Task to Emotion Analysis in Texts",
    author = "Xia, Rui and Ding, Zixiang",
    booktitle = "Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics",
    year = "2019",
    pages = "1003--1012"
}
```

**English Dataset:**
```bibtex
@inproceedings{singh2021end,
    title = "An End-to-End Network for Emotion-Cause Pair Extraction",
    author = "Singh, Aaditya and others",
    year = "2021"
}
```

**DQAN Model:**
```bibtex
@article{li2021dual,
    title = "A Dual-Questioning Attention Network for Emotion-Cause Pair Extraction with Context Awareness",
    author = "Li, Xiangju and others",
    journal = "arXiv preprint arXiv:2104.07221",
    year = "2021"
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Naveed Afzal**

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page or submit a pull request.

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This repository is intended for research and educational purposes. The implementations are based on published papers, and the datasets are provided for reproducibility of research results.
