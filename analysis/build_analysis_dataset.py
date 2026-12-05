import sys
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (
    TRAIN_ACCURACY_THRESHOLD,
    TEST_ACCURACY_THRESHOLD,
    CONSECUTIVE_EVALS,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Training CSV files
TRAINING_FILES = {
    0: "seed_0_two_blocks_100k.csv",
    1: "seed_1.csv",
    2: "seed_2.csv",
    3: "seed_3.csv",
}

SPECTRAL_FILE = RESULTS / "initial_spectral_features_two_blocks.csv"

FEATURES = [
    "spectral_norm",
    "stable_rank",
    "effective_rank",
    "mean_singular_value",
    "std_singular_value",
]


def first_consecutive_index(condition, count):
    """Return the start index of the first qualifying consecutive run."""
    condition = np.asarray(condition, dtype=bool)

    for i in range(len(condition) - count + 1):
        if condition[i:i + count].all():
            return i

    return None


def longest_true_run(values):
    longest = current = 0

    for value in values:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


def analyze_training(seed, filename):
    df = pd.read_csv(RESULTS / filename)
    df = df.sort_values("step").reset_index(drop=True)

    steps = df["step"].to_numpy()
    train = df["train_accuracy"].to_numpy()
    test = df["test_accuracy"].to_numpy()

    memorized = train >= TRAIN_ACCURACY_THRESHOLD

    generalized = (
        (train >= TRAIN_ACCURACY_THRESHOLD)
        & (test >= TEST_ACCURACY_THRESHOLD)
    )

    memorization_idx = first_consecutive_index(
        memorized, CONSECUTIVE_EVALS
    )

    generalization_idx = first_consecutive_index(
        generalized, CONSECUTIVE_EVALS
    )

    memorization_onset = (
        int(steps[memorization_idx])
        if memorization_idx is not None else np.nan
    )

    memorization_step = (
        int(steps[memorization_idx + CONSECUTIVE_EVALS - 1])
        if memorization_idx is not None else np.nan
    )

    generalization_onset = (
        int(steps[generalization_idx])
        if generalization_idx is not None else np.nan
    )

    generalization_step = (
        int(steps[generalization_idx + CONSECUTIVE_EVALS - 1])
        if generalization_idx is not None else np.nan
    )

    if generalization_idx is None:
        post_test = np.array([])
        stability_fraction = np.nan
        stable_to_end = False
        longest_drop = np.nan
        below_count = np.nan
        minimum_accuracy = np.nan
        max_accuracy_drop = np.nan

    else:
        post_test = test[generalization_idx:]

        below_threshold = post_test < TEST_ACCURACY_THRESHOLD

        stability_fraction = float(
            (~below_threshold).mean()
        )

        stable_to_end = bool(
            (~below_threshold).all()
        )

        longest_drop = longest_true_run(below_threshold)

        below_count = int(below_threshold.sum())

        minimum_accuracy = float(post_test.min())

        consecutive_drops = post_test[:-1] - post_test[1:]

        max_accuracy_drop = (
            float(max(0, consecutive_drops.max()))
            if len(consecutive_drops) > 0 else 0.0
        )

    return {
        "seed": seed,
        "memorization_onset_step": memorization_onset,
        "memorization_step": memorization_step,
        "generalization_onset_step": generalization_onset,
        "generalization_step": generalization_step,
        "final_train_accuracy": float(train[-1]),
        "final_test_accuracy": float(test[-1]),
        "final_loss": float(df["loss"].iloc[-1]),
        "stability_fraction": stability_fraction,
        "stable_to_end": stable_to_end,
        "longest_below_threshold_run": longest_drop,
        "below_threshold_evaluations": below_count,
        "minimum_post_onset_accuracy": minimum_accuracy,
        "max_accuracy_drop": max_accuracy_drop,
        "total_evaluations": len(df),
    }


def main():
    print("Loading two-block spectral features...")

    spectral = pd.read_csv(SPECTRAL_FILE)

    # Keep only the four completed training seeds.
    spectral = spectral[spectral["seed"].isin(TRAINING_FILES)]

    # Convert 11 matrices × 5 measurements into 55 columns per seed.
    wide = spectral.pivot(
        index="seed",
        columns="layer",
        values=FEATURES
    )

    wide.columns = [
        f"{layer}__{feature}"
        for feature, layer in wide.columns
    ]

    wide = wide.reset_index()

    print("Extracting training outcomes...")

    outcomes = []

    for seed, filename in TRAINING_FILES.items():
        result = analyze_training(seed, filename)
        outcomes.append(result)

    outcomes = pd.DataFrame(outcomes)

    # Combine initialization features and training outcomes.
    final = wide.merge(outcomes, on="seed", validate="one_to_one")

    final = final.sort_values("seed")

    output_file = RESULTS / "initialization_generalization_analysis.csv"
    final.to_csv(output_file, index=False)

    print("\n========== ANALYSIS DATASET ==========")
    print("Seeds:", len(final))
    print("Spectral features:", len(FEATURES) * 11)
    print("Total columns:", len(final.columns))
    print("\nTraining outcomes:")
    print(
        final[
            [
                "seed",
                "memorization_step",
                "generalization_step",
                "final_test_accuracy",
                "stability_fraction",
                "stable_to_end",
            ]
        ].to_string(index=False)
    )

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()