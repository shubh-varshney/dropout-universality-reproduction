# Dropout Universality — Research Reproduction

## Overview

This project aims to reproduce selected experimental results from the 2026 research paper *Dropout Universality: Scaling Laws and Optimal Scheduling at the Edge-of-Chaos*.

The main objective is to understand the behaviour of dropout in deep neural networks, investigate mean-field scaling laws, and study the effects of different layer-wise dropout schedules under limited computational resources.

## Experiments

- Mean-field scaling analysis
- Edge-of-chaos dynamics
- Uniform and non-uniform dropout scheduling
- MLP training on CIFAR-10
- Comparison across different random seeds

## Project Structure

- `01_meanfield.py` — Mean-field experiments.
- `02_train_mlp.py` — Neural network training experiments.
- `03_summarize.py` — Experimental result analysis.
- `figures/` — Generated plots and visualisations.
- `results/` — Experimental results.
- `requirements-locked.txt` — Python dependencies.

## Computational Environment

The experiments were conducted on an Apple M4 MacBook using Python and PyTorch. Some experimental configurations were reduced due to computational limitations.

## Project Status

- [x] Initial research paper study
- [x] Mean-field experiments
- [x] Dropout scheduling experiments
- [x] Result visualisation
- [ ] Detailed comparison with original paper
- [ ] Extended experiments
- [ ] Investigation of alternative dropout schedules

## Disclaimer

This is an independent, partial reproduction of the original research paper and is an ongoing research project.