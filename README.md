# Predicting Grokking in Transformers Using Initialization-Time Spectral Features

> **Research Status:** Experimental — preliminary multi-seed results obtained; predictive validation is still in progress.

## 1. Overview

Grokking is a phenomenon in which a neural network first memorizes its training data and, after extended training, suddenly begins to generalize to previously unseen examples.

This project investigates whether the spectral properties of a Transformer’s weight matrices at initialization contain information about its future learning behaviour.

The central research question is:

**Can the spectral properties of a Transformer at initialization predict whether, and potentially when, it will transition from memorization to generalization?**

Rather than focusing only on the model's behaviour during training, this research examines mathematical properties of its initial weight matrices and compares them with the model's subsequent training outcomes.

The experiments use modular addition as a controlled task and a small Transformer architecture to study the relationship between initialization-time spectral characteristics and grokking behaviour.

## 2. Research Motivation

Grokking demonstrates that memorization and generalization can occur at substantially different stages of neural network training.

A model may achieve nearly perfect training accuracy while performing poorly on unseen examples. After many additional optimization steps, its test accuracy may increase sharply.

This raises an interesting question:

**Can we identify useful indicators of a model's future generalization behaviour before training begins?**

The project explores this question through spectral analysis of Transformer weight matrices.

If meaningful relationships exist, initialization-time measurements could potentially help characterize differences in learning trajectories across independently initialized models.

At this stage, this is a research hypothesis, not an established result.

## 3. Experimental Task: Modular Addition

The experiments use modular addition:

\[
(a+b)\bmod 97
\]

The model receives two integers and must predict their sum modulo 97.

For example:

\[
(12+15)\bmod 97=27
\]

The modulus 97 is prime, providing a structured mathematical task for studying generalization.

### Dataset Details

| Property | Value |
|---|---:|
| Modulus | 97 |
| Vocabulary size | 98 |
| Total ordered examples | 9,409 |
| Commutative orbits | 4,753 |
| Training examples | 2,821 |
| Testing examples | 6,588 |
| Training proportion | Approximately 30% |
| Testing proportion | Approximately 70% |
| Split seed | 10000 |
| Data leakage | 0 examples |

### Orbit-Based Data Splitting

Modular addition is commutative:

\[
(a+b)\bmod 97=(b+a)\bmod 97
\]

Therefore, the dataset is divided using commutative orbits.

An orbit groups the examples:

\[
(a,b)\quad\text{and}\quad(b,a)
\]

Both examples are assigned to the same split.

This prevents reversed versions of a training example from appearing in the test set and reduces potential data leakage.

## 4. Transformer Architecture

The current experiments use a two-block Transformer.

### Architecture Configuration

| Parameter | Configuration |
|---|---:|
| Embedding dimension | 64 |
| Attention heads | 4 |
| Transformer blocks | 2 |
| MLP hidden dimension | 128 |
| Activation | GELU |
| Normalization | LayerNorm |
| Total parameters | 79,841 |

The model processes the input sequence and predicts the modular addition result.

### Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 1.0 |
| Batch size | 512 |
| Total training steps | 100,000 |
| Evaluation interval | 1,000 steps |
| Training accuracy threshold | 0.95 |
| Generalization test threshold | 0.80 |
| Consecutive evaluations required | 5 |

The experiments use multiple random seeds to investigate how different initializations affect training outcomes.

## 5. Initialization-Time Spectral Analysis

The main idea is to measure the spectral characteristics of the model's weight matrices before training.

For each two-dimensional parameter matrix, the singular values are calculated and used to derive five measurements.

### Extracted Spectral Features

1. **Spectral Norm**  
   The largest singular value of a matrix. It describes the maximum amplification associated with the matrix.

2. **Stable Rank**  
   A measure of effective dimensionality calculated using the Frobenius norm and spectral norm.

3. **Effective Rank**  
   A measure of how the singular values are distributed across the matrix.

4. **Mean Singular Value**  
   The average of the singular values.

5. **Standard Deviation of Singular Values**  
   Measures the spread of the singular values.

### Matrices Analyzed

The current two-block architecture contains 11 two-dimensional parameter matrices:

- Token embedding
- Position embedding
- Attention input projection — Block 0
- Attention output projection — Block 0
- MLP input projection — Block 0
- MLP output projection — Block 0
- Attention input projection — Block 1
- Attention output projection — Block 1
- MLP input projection — Block 1
- MLP output projection — Block 1
- Final output layer

Therefore:

\[
11\text{ matrices}\times5\text{ measurements}=55\text{ features per seed}
\]

### Current Extraction Results

| Property | Result |
|---|---:|
| Initialization seeds analyzed | 30 |
| Matrices per seed | 11 |
| Features per seed | 55 |
| Total matrix records | 330 |
| Total spectral measurements | 1,650 |

The extracted two-block spectral dataset is stored in:

`results/initial_spectral_features_two_blocks.csv`

An earlier one-block dataset is preserved separately:

`results/initial_spectral_features_one_block.csv`

The one-block and two-block datasets are kept separate because their architectures contain different numbers of matrices and parameters.

## 6. Training Experiments

The two-block Transformer has currently been trained using four random seeds: 0, 1, 2, and 3.

All four completed runs demonstrated a transition from high training accuracy with poor test accuracy to high test accuracy.

### Definitions of Memorization and Generalization

To avoid treating a temporary accuracy increase as a genuine transition, consecutive evaluation requirements are used.

**Memorization confirmation:**

Training accuracy must remain at or above 95% for five consecutive evaluations.

**Generalization confirmation:**

Both training accuracy and test accuracy must remain at or above their respective thresholds:

\[
\text{Train Accuracy}\geq0.95
\]

\[
\text{Test Accuracy}\geq0.80
\]

for five consecutive evaluations.

The reported confirmation step is the fifth evaluation in the qualifying sequence.

### Two-Block Training Results

| Seed | Memorization Confirmation | Generalization Confirmation | Final Test Accuracy |
|---|---:|---:|---:|
| 0 | 5,000 | 36,000 | 100.00% |
| 1 | 5,000 | 32,000 | 99.95% |
| 2 | 6,000 | 20,000 | 100.00% |
| 3 | 5,000 | 29,000 | 100.00% |

### Preliminary Summary

| Measurement | Result |
|---|---:|
| Completed training runs | 4 |
| Runs reaching generalization threshold | 4 |
| Mean generalization confirmation step | 29,250 |
| Median generalization confirmation step | 30,500 |

These results show that grokking-like behaviour can be reproduced across the four tested initializations under the current experimental configuration.

However, four runs are not sufficient to establish broad reproducibility or a reliable relationship between initialization features and generalization timing.

## 7. Post-Generalization Stability Analysis

An important observation from the experiments is that reaching the generalization threshold does not necessarily mean the model maintains high test accuracy throughout the remainder of training.

All four runs experienced at least one test-accuracy drop below the 80% threshold after their initial generalization onset.

The following table summarizes the post-onset behaviour.

| Seed | Stability Fraction | Evaluations Below Threshold | Minimum Post-Onset Test Accuracy | Stable to End |
|---|---:|---:|---:|---|
| 0 | 97.10% | 2 | 36.16% | No |
| 1 | 91.78% | 6 | 13.89% | No |
| 2 | 94.12% | 5 | 9.12% | No |
| 3 | 94.74% | 4 | 13.10% | No |

**Stability fraction** is the proportion of evaluations from the initial generalization onset through the final evaluation where test accuracy remains at or above 80%.

### Key Observation

The model can achieve nearly perfect test accuracy and subsequently experience substantial performance drops.

This suggests that the following should be treated as separate research outcomes:

- Whether a model reaches generalization.
- When it first reaches generalization.
- Whether it maintains generalization.
- How stable its performance is after the transition.

Consequently, the analysis does not rely exclusively on final test accuracy or the first successful threshold crossing.

The trajectory plot is available at:

`results/generalization_trajectories.png`

## 8. Preliminary Spectral Correlation Analysis

An initial correlation analysis was performed using the four completed training runs.

The analysis compared initialization-time spectral features with the generalization confirmation step.

Some features showed strong apparent correlations in this small sample.

Examples include:

| Spectral Feature | Matrix | Pearson Correlation |
|---|---|---:|
| Spectral norm | Block 0 MLP input projection | 0.935 |
| Spectral norm | Position embedding | -0.893 |
| Stable rank | Block 0 MLP input projection | -0.917 |
| Effective rank | Block 0 MLP input projection | 0.982 |
| Effective rank | Position embedding | 0.970 |
| Mean singular value | Block 0 attention output projection | 0.940 |
| Standard deviation | Block 0 MLP input projection | -0.946 |

### Important Limitations

These correlations are exploratory observations, not evidence of predictive performance.

There are several reasons:

1. Only four completed training runs are included.
2. Correlations calculated from four observations can change substantially when additional seeds are added.
3. Fifty-five spectral features were examined, creating a multiple-comparisons problem.
4. The same four runs were used to explore the relationships, so they cannot also serve as an independent held-out validation set.

Therefore, no conclusion about reliable prediction can currently be drawn.

A larger set of completed training experiments and a separate validation strategy are required.

## 9. Current Research Progress

| Component | Status |
|---|---|
| Modular addition dataset | Completed |
| Orbit-based train/test split | Completed |
| Transformer implementation | Completed |
| One-block baseline experiments | Completed |
| Two-block architecture | Implemented |
| Four two-block training runs | Completed |
| Thirty-seed initialization spectral extraction | Completed |
| Spectral feature dataset | Generated |
| Training outcome extraction | Implemented |
| Generalization stability analysis | Completed for four runs |
| Generalization trajectory visualization | Generated |
| Preliminary correlation analysis | Completed |
| Remaining two-block training runs | Pending |
| Larger-sample statistical analysis | Pending |
| Independent predictive validation | Pending |

The current stage is an initial multi-seed investigation. The next major objective is to complete more training runs and evaluate whether the observed relationships remain meaningful with a larger sample.

## 10. Project Structure

The repository is organized into the following main components:

```text
Grokking-Prediction/
│
├── analysis/
│   ├── spectral_analysis.py
│   ├── build_analysis_dataset.py
│   └── plot_generalization_trajectories.py
│
├── experiments/
│   └── train.py
│
├── results/
│   ├── initial_spectral_features_one_block.csv
│   ├── initial_spectral_features_two_blocks.csv
│   ├── initialization_generalization_analysis.csv
│   ├── seed_0_two_blocks_100k.csv
│   ├── seed_1.csv
│   ├── seed_2.csv
│   ├── seed_3.csv
│   └── generalization_trajectories.png
│
├── config.py
├── dataset.py
├── model.py
└── README.md
```

Additional training checkpoints are generated and stored as model files.

The exact set of files may evolve as further experiments and analyses are added.

## 11. Technologies and Tools

- **Python** — Experimental implementation and analysis.
- **PyTorch** — Transformer implementation and model training.
- **NumPy** — Dataset preparation and numerical operations.
- **Pandas** — Experimental results and CSV analysis.
- **Matplotlib** — Training trajectory visualization.
- **CUDA** — GPU-accelerated model training.
- **Git and GitHub** — Version control and research tracking.

### Experimental Environment

| Component | Configuration |
|---|---|
| Operating System | Windows |
| Python | 3.10.5 |
| PyTorch | 2.5.1+cu121 |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU |
| CUDA availability | Enabled |

## 12. Limitations and Future Work

### Current Limitations

1. **Small training sample:** Only four two-block training runs have been completed.
2. **Limited statistical reliability:** Preliminary correlations are based on four observations.
3. **Multiple comparisons:** Examining 55 features increases the possibility of finding apparently strong correlations by chance.
4. **Training instability:** All four models experienced post-generalization accuracy drops.
5. **Predictive validity:** No independent validation has yet established that initialization-time spectral features predict future generalization.

### Planned Work

1. Complete additional two-block training runs across the remaining planned seeds.
2. Expand the initialization-to-outcome analysis dataset.
3. Re-examine spectral correlations using the larger sample.
4. Account for multiple comparisons and statistical uncertainty.
5. Separate exploratory analysis from independent validation.
6. Investigate whether spectral features relate to:
   - Memorization timing.
   - Generalization timing.
   - Generalization stability.
   - Final test accuracy.
7. Compare the usefulness of individual spectral measurements and combinations of features.

The objective is to determine whether initialization-time spectral measurements provide statistically meaningful information about subsequent learning behaviour.

## 13. Research Summary

This project investigates the relationship between the initialization-time spectral properties of Transformer weight matrices and grokking behaviour on modular addition.

The current experimental pipeline includes:

- A controlled modular addition task modulo 97.
- An orbit-based train/test split to prevent reversed-pair leakage.
- A two-block Transformer with 79,841 parameters.
- Initialization-time spectral extraction from 11 weight matrices.
- Five spectral measurements per matrix.
- Thirty initialization profiles, producing 330 matrix records and 55 features per seed.
- Four completed two-block training runs.
- Training outcome extraction and post-generalization stability analysis.
- Preliminary correlation analysis.

All four completed training runs reached the generalization threshold. However, substantial post-generalization instability was also observed.

The initial correlation analysis identified potentially interesting relationships between certain spectral measurements and generalization timing. These observations remain preliminary because the analysis currently includes only four completed training runs.

**The central research question remains open: whether initialization-time spectral features can reliably predict the future generalization behaviour of a Transformer.**

The next stage is to expand the training sample and conduct more rigorous statistical and predictive validation.