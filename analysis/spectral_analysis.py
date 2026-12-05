import sys
import csv
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import numpy as np

from config import RANDOM_SEEDS
from models.transformer import GrokkingTransformer


def extract_features(seed):
    torch.manual_seed(seed)

    model = GrokkingTransformer()
    results = []

    for name, parameter in model.named_parameters():

        if parameter.ndim != 2:
            continue

        matrix = parameter.detach().cpu().float()

        singular_values = torch.linalg.svdvals(matrix)
        singular_values = singular_values.numpy()

        total = np.sum(singular_values ** 2)

        probabilities = singular_values / (
            singular_values.sum() + 1e-12
        )

        entropy = -np.sum(
            probabilities * np.log(probabilities + 1e-12)
        )

        features = {
            "seed": seed,
            "layer": name,
            "spectral_norm": float(singular_values.max()),
            "stable_rank": float(
                total / (singular_values.max() ** 2 + 1e-12)
            ),
            "effective_rank": float(np.exp(entropy)),
            "mean_singular_value": float(singular_values.mean()),
            "std_singular_value": float(singular_values.std()),
        }

        results.append(features)

    return results


if __name__ == "__main__":

    all_results = []

    for seed in RANDOM_SEEDS:
        all_results.extend(extract_features(seed))
        print(f"Extracted spectral features: seed {seed}")

    output = Path(__file__).resolve().parents[1] / "results"
    output.mkdir(exist_ok=True)

    csv_path = output / "initial_spectral_features_two_blocks.csv"

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\nSpectral extraction completed!")
    print("Total matrices analysed:", len(all_results))
    print("Saved to:", csv_path)
