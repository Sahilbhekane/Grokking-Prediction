# Predicting Grokking in Transformers Using Initialization-Time Spectral Features

> **Research Status:** Experimental Framework Implemented · Preliminary Grokking Observed · Predictive Analysis in Progress

## 1. Overview

Grokking is a phenomenon in neural networks where a model initially memorizes its training data but only begins to generalize to unseen examples after extended training.

This research investigates whether **initialization-time spectral features of Transformer weight matrices can help predict the emergence and timing of grokking**.

The central research question is:

> Can the spectral properties of a Transformer at initialization predict whether, and potentially when, it will transition from memorization to generalization?

The project uses modular addition modulo 97 as a controlled mathematical learning task and implements Transformer architectures using PyTorch.

The experimental framework includes leakage-resistant dataset splitting, model initialization analysis, GPU-based training, and evaluation of training and testing accuracy.

**Research hypothesis:** Initialization-time spectral characteristics may contain information about a model's subsequent generalization behaviour. This hypothesis remains under investigation and has not yet been established.

---

## 2. Research Objectives

- Implement a reproducible Transformer training framework.
- Investigate grokking using modular addition.
- Prevent information leakage through orbit-based dataset splitting.
- Extract spectral features from model weights before training.
- Compare different Transformer architectures and training configurations.
- Investigate relationships between initialization-time spectral features and subsequent generalization.
- Evaluate predictive performance across multiple random seeds.

---

## 3. Experimental Task

We use modular addition:

\[
(a+b)\bmod 97
\]

For example:

\[
(12+15)\bmod 97=27
\]

This task provides a controlled mathematical environment in which memorization and generalization can be measured separately.

### Dataset Configuration

| Property | Value |
|---|---:|
| Modulus | 97 |
| Total examples | 9,409 |
| Total orbits | 4,753 |
| Training examples | 2,821 |
| Testing examples | 6,588 |
| Training split | ~30% |
| Testing split | ~70% |
| Leaked examples | 0 |

### Orbit-Based Splitting

Modular addition is commutative:

\[
(a+b)\bmod 97=(b+a)\bmod 97
\]

A conventional random split could place `(a,b)` in training and `(b,a)` in testing, creating information leakage.

To prevent this, ordered pairs belonging to the same commutative orbit are grouped before splitting.

The dataset is divided at the orbit level, ensuring that both `(a,b)` and `(b,a)` remain in the same partition.

**Validation result:** Zero leaked examples. Dataset validation passed.

---

## 4. Model Architecture

Two Transformer configurations have been investigated.

### Architecture A: Single-Block Transformer

| Component | Configuration |
|---|---|
| Embedding dimension | 64 |
| Attention heads | 4 |
| Transformer blocks | 1 |
| MLP dimension | 128 |
| Activation | GELU |
| Normalization | LayerNorm |
| Parameters | 46,369 |
| Input | `[a, b, equals]` |
| Prediction | Modular addition result |

### Architecture B: Two-Block Transformer

| Component | Configuration |
|---|---|
| Embedding dimension | 64 |
| Attention heads | 4 |
| Transformer blocks | 2 |
| MLP dimension | 128 |
| Activation | GELU |
| Normalization | LayerNorm |
| Parameters | 79,841 |
| Input | `[a, b, equals]` |
| Prediction | Modular addition result |

The architecture is configurable through `config.py` using `NUM_BLOCKS`.

### Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 512 |
| Weight decay | 1.0 or 0.1 |
| Extended training duration | 100,000 steps |
| Evaluation interval | 1,000 steps |
| Progress logging interval | 1,000 steps |
| Planned random seeds | 30 |

The experiments use different training durations and weight-decay settings to investigate their effects on memorization and generalization.

---

## 5. Research Methodology

The experimental pipeline consists of the following stages:

```text
       Modular Addition Dataset
                  |
                  v
       Orbit-Based Data Splitting
                  |
                  v
        Transformer Initialization
                  |
          +-------+-------+
          |               |
          v               v
   Spectral Feature    Model Training
     Extraction            |
          |                v
          |         Train/Test Evaluation
          |                |
          +-------+--------+
                  |
                  v
          Experimental Analysis
                  |
                  v
       Generalization Prediction
                  |
                  v
          Statistical Evaluation
```

### Spectral Feature Extraction

The central research component is the extraction of spectral properties from Transformer weight matrices before training.

The current implementation extracts:

1. Spectral norm: largest singular value.
2. Stable rank: ratio of squared Frobenius norm to squared spectral norm.
3. Effective rank: entropy-based measure of the singular value distribution.
4. Mean singular value.
5. Standard deviation of singular values.

These features are extracted from two-dimensional model weight matrices at initialization.

### Current Spectral Dataset

| Property | Result |
|---|---:|
| Random seeds analysed | 30 |
| Weight matrices per seed | 7 |
| Total feature records | 210 |
| Feature columns | 7 |
| Spectral metrics | 5 |

Generated file:

`initial_spectral_features.csv`

The resulting dataset contains initialization-time spectral measurements for subsequent experimental analysis.

The relationship between these measurements and actual grokking outcomes remains to be evaluated.

---

## 6. Experimental Results

Several preliminary experiments have been conducted using random seed 0.

### Experiment A: Single Block, Weight Decay 1.0

| Metric | Result |
|---|---:|
| Transformer blocks | 1 |
| Parameters | 46,369 |
| Weight decay | 1.0 |
| Training steps | 20,000 |
| Final training accuracy | 100% |
| Final test accuracy | ~0.243% |
| Generalization | Not observed |

**Observation:** The model memorized the training examples but failed to generalize to unseen examples.

### Experiment B: Single Block, Weight Decay 0.1

| Metric | Result |
|---|---:|
| Transformer blocks | 1 |
| Parameters | 46,369 |
| Weight decay | 0.1 |
| Training steps | 20,000 |
| Mean training accuracy | ~97.83% |
| Mean test accuracy | ~0.17% |
| Maximum test accuracy | ~0.592% |
| Generalization | Not observed |

**Observation:** Changing weight decay alone did not produce successful generalization in this experiment.

### Experiment C: Extended Training

| Metric | Result |
|---|---:|
| Transformer blocks | 1 |
| Parameters | 46,369 |
| Weight decay | 1.0 |
| Training steps | 100,000 |
| Final training accuracy | 100% |
| Final test accuracy | ~0.167% |
| Memorization step | 5,000 |
| Generalization | Not observed |

**Observation:** Extending training from 20,000 to 100,000 steps did not produce a grokking transition with the single-block architecture.

### Experiment D: Two-Block Transformer

| Metric | Result |
|---|---:|
| Transformer blocks | 2 |
| Parameters | 79,841 |
| Weight decay | 1.0 |
| Training steps | 100,000 |
| Memorization step | 5,000 |
| Generalization threshold reached | 36,000 |
| Final training accuracy | 100% |
| Final test accuracy | 100% |
| Correct test predictions | 6,588 / 6,588 |

**Observation:** The two-block Transformer successfully generalized to all unseen test examples.

The training progression showed an initial memorization phase followed by a substantial increase in testing accuracy:

| Training Step | Training Accuracy | Testing Accuracy |
|---:|---:|---:|
| 5,000 | 96.3% | 0.5% |
| 10,000 | 100% | 1.0% |
| 15,000 | 80.2% | 1.0% |
| 20,000 | 17.9% | 1.2% |
| 25,000 | 100% | 3.0% |
| 30,000 | 100% | 18.8% |
| 35,000 | 100% | 100% |
| 40,000 | 100% | 100% |

The training script reported the generalization threshold at step 36,000, based on its requirement for five consecutive successful evaluations.

This behaviour is consistent with grokking: delayed generalization following an initial memorization phase.

---

## 7. Experimental Comparison

| Experiment | Blocks | Weight Decay | Steps | Final Test Accuracy | Generalization |
|---|---:|---:|---:|---:|---|
| A | 1 | 1.0 | 20,000 | 0.243% | No |
| B | 1 | 0.1 | 20,000 | 0.167% | No |
| C | 1 | 1.0 | 100,000 | 0.167% | No |
| D | 2 | 1.0 | 100,000 | 100% | Yes |

### Preliminary Interpretation

The experiments reveal an interesting difference between the two architectures.

- The single-block Transformer memorized the training examples but did not generalize, even after 100,000 training steps.
- The two-block Transformer demonstrated delayed generalization and eventually achieved 100% test accuracy.
- Changing the number of Transformer blocks coincided with a substantial change in observed learning behaviour.

These results motivate further investigation into architecture, initialization and grokking.

However, the experiments currently use one random seed per configuration. Additional repetitions are required before attributing the observed difference to architecture or drawing general conclusions.

---

## 8. Current Project Progress

| Component | Status |
|---|---|
| Research question and hypothesis | Completed |
| Project structure | Completed |
| Dataset generation | Completed |
| Orbit-based splitting | Completed |
| Data leakage validation | Passed |
| Single-block Transformer | Completed |
| Configurable multi-block Transformer | Completed |
| Model execution tests | Passed |
| GPU training pipeline | Completed |
| Accuracy and loss tracking | Completed |
| Initial training experiments | Completed |
| Extended training experiment | Completed |
| Successful preliminary grokking observation | Achieved |
| Spectral feature extraction | Implemented |
| Initial spectral feature dataset | Generated |
| Multiple-seed grokking validation | In progress |
| Spectral feature-outcome analysis | Pending |
| Predictive model | Pending |
| Statistical evaluation | Pending |
| Final research conclusions | Pending |

---

## 9. Technology Stack

- **Language:** Python 3.10
- **Deep Learning:** PyTorch 2.5.1
- **Numerical Computing:** NumPy
- **Data Analysis:** Pandas
- **Visualization:** Matplotlib
- **Development Environment:** Visual Studio Code
- **Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU
- **Compute:** CUDA

---

## 10. Project Structure

```text
Grokking-Prediction/
│
├── analysis/
│   ├── evaluate.py
│   └── spectral_analysis.py
│
├── data/
│
├── experiments/
│   └── train.py
│
├── models/
│   └── transformer.py
│
├── results/
│   ├── seed_0_baseline_A.csv
│   ├── seed_0_baseline_B.csv
│   ├── seed_0_extended_100k.csv
│   ├── seed_0_two_blocks_100k.csv
│   ├── model_seed_0_extended_100k.pt
│   ├── model_seed_0_two_blocks_100k.pt
│   └── initial_spectral_features.csv
│
├── config.py
├── dataset.py
├── main.py
├── test_model.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The results directory may contain additional plots, checkpoints and experiment files.*

---

## 11. Next Steps

The next phase focuses on validating and analysing the observed grokking behaviour.

1. Repeat the successful two-block experiment across additional random seeds.
2. Record memorization steps, generalization steps and final accuracies.
3. Extract corresponding initialization-time spectral features for each seed.
4. Compare spectral measurements between models that generalize and models that do not.
5. Investigate whether spectral features contain useful predictive information.
6. Develop and evaluate a suitable prediction method.
7. Perform statistical analysis and document limitations.

The immediate priority is reproducibility across multiple seeds, followed by connecting initialization-time measurements with actual training outcomes.

---

## 12. Research Scope and Limitations

- Current experimental results are preliminary and based on individual random seeds.
- The successful grokking observation has been demonstrated with the two-block Transformer for seed 0.
- The single-block and two-block configurations differ in model capacity.
- The current orbit-based split is a deliberate leakage-resistant experimental design, not an exact reproduction of the original modular-addition split.
- Spectral features have been extracted, but their predictive relationship with grokking has not been established.
- Further experiments are required to assess reproducibility and statistical significance.
- A predictive model has not yet been validated.

The research will distinguish between observed experimental results and hypotheses that remain to be tested.

---

## 13. Research Summary

This project investigates whether initialization-time spectral properties of Transformer weight matrices can provide useful information about future grokking behaviour.

The experimental framework includes modular addition dataset generation, orbit-based leakage-resistant splitting, configurable Transformer architectures, GPU-based training, accuracy tracking and spectral feature extraction.

Initial experiments demonstrated memorization without generalization in a single-block Transformer. A subsequent two-block experiment successfully demonstrated delayed generalization, achieving 100% test accuracy on 6,588 unseen examples.

This provides a useful experimental foundation for investigating the relationship between model initialization and subsequent generalization behaviour.

**Research Status: Experimental framework implemented, preliminary grokking observed, and initialization-time spectral analysis underway.**