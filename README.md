# GAN - Generative Adversarial Network for Tabular Data

A PyTorch implementation of a Generative Adversarial Network (GAN) for generating synthetic tabular data, trained on the Adult Census Income dataset.

## Overview

This project implements a GAN architecture consisting of:
- **Generator**: A neural network that learns to generate realistic synthetic data from random noise.
- **Discriminator**: A neural network that learns to distinguish between real and generated data.

The model is designed to work with tabular/structured data, specifically the Adult Census Income dataset.

## Project Structure

```
gan/
├── data/                   # real dataset
├── models/                 # saved model checkpoints
├── modules/
│   ├── discriminator.py    # discriminator network architecture
│   ├── generator.py        # generator network architecture
│   ├── preprocessor.py     # data preprocessing utilities
│   └── train.py            # training loop and utilities
├── training.py             # main training script
├── pyproject.toml          # project dependencies
└── README.md
```

## Installation

1. Clone the repository:
```bash
$ git clone https://github.com/rzkamalia/gan.git
$ cd gan
```

2. Then:

```bash
$ uv sync
$ source .venv/bin/activate
```

## Data Preprocessing

The preprocessing pipeline includes:
1. **Loading**: Reads CSV data and filters selected columns.
2. **Label Encoding**: Converts categorical features to numerical values.
3. **Train/Val Split**: 70/30 split for training and validation.

## Acknowledgments

- Dataset: [Adult Census Income Dataset](https://archive.ics.uci.edu/ml/datasets/adult) from UCI Machine Learning Repository.
