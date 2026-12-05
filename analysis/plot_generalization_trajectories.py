import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

FILES = {
    0: "seed_0_two_blocks_100k.csv",
    1: "seed_1.csv",
    2: "seed_2.csv",
    3: "seed_3.csv",
}

fig, ax = plt.subplots(figsize=(11, 6))

for seed, filename in FILES.items():
    df = pd.read_csv(RESULTS / filename)

    ax.plot(
        df["step"],
        df["test_accuracy"],
        label=f"Seed {seed}"
    )

ax.axhline(
    y=0.80,
    linestyle="--",
    label="Generalization threshold (80%)"
)

ax.set_xlabel("Training steps")
ax.set_ylabel("Test accuracy")
ax.set_title("Generalization Trajectories: Two-Block Transformer")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

output = RESULTS / "generalization_trajectories.png"
fig.savefig(output, dpi=300)
plt.show()

print("Saved:", output)