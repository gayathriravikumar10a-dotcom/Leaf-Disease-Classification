import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "evaluation"
GRAPHS = ROOT / "outputs" / "graphs"

with open(EVAL / "cnn_metrics.json", encoding="utf-8") as f:
    cnn = json.load(f)

with open(EVAL / "mobilenet_metrics.json", encoding="utf-8") as f:
    mobile = json.load(f)

models = ["Custom CNN", "MobileNetV2"]

comparison = pd.DataFrame({
    "Model": models,
    "Accuracy": [cnn["accuracy"], mobile["accuracy"]],
    "Macro Precision": [cnn["macro_precision"], mobile["macro_precision"]],
    "Macro Recall": [cnn["macro_recall"], mobile["macro_recall"]],
    "Macro F1-score": [cnn["macro_f1_score"], mobile["macro_f1_score"]],
    "Training Time (minutes)": [
        cnn["training_time_seconds"] / 60,
        mobile["total_training_pipeline_time_seconds"] / 60
    ],
    "Inference Time (ms/image)": [
        cnn["inference_ms_per_image"],
        mobile["inference_ms_per_image"]
    ]
})

comparison.to_csv(EVAL / "model_comparison.csv", index=False)

with open(EVAL / "model_comparison.json", "w", encoding="utf-8") as f:
    json.dump(comparison.to_dict(orient="records"), f, indent=4)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# Classification metrics graph
metric_columns = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1-score"
]

x = np.arange(len(metric_columns))
width = 0.35

plt.figure(figsize=(11, 6))
plt.bar(
    x - width / 2,
    comparison.loc[0, metric_columns].values,
    width,
    label="Custom CNN"
)
plt.bar(
    x + width / 2,
    comparison.loc[1, metric_columns].values,
    width,
    label="MobileNetV2"
)

plt.xticks(x, metric_columns, rotation=10)
plt.ylabel("Score")
plt.ylim(0, 1.08)
plt.title("Custom CNN vs MobileNetV2 - Classification Performance")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPHS / "model_performance_comparison.png", dpi=300)
plt.close()

# Training time graph
plt.figure(figsize=(9, 5))
plt.bar(models, comparison["Training Time (minutes)"])
plt.ylabel("Minutes")
plt.title("Total Training Pipeline Time Comparison")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPHS / "training_time_comparison.png", dpi=300)
plt.close()

# Inference time graph
plt.figure(figsize=(9, 5))
plt.bar(models, comparison["Inference Time (ms/image)"])
plt.ylabel("Milliseconds per image")
plt.title("Inference Time Comparison")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(GRAPHS / "inference_time_comparison.png", dpi=300)
plt.close()

# Create Markdown table without optional tabulate dependency
markdown_table = comparison.to_csv(
    sep="|",
    index=False,
    lineterminator="\n"
)

# Convert CSV-style output into a Markdown table
lines = markdown_table.strip().splitlines()
markdown_table = "\n".join([
    "|" + line + "|"
    for line in lines
])
header_columns = lines[0].split("|")
separator = "|" + "|".join(["---"] * len(header_columns)) + "|"
markdown_table = markdown_table.splitlines()[0] + "\n" + separator + "\n" + "\n".join(markdown_table.splitlines()[1:])

winner = comparison.loc[
    comparison["Macro F1-score"].idxmax(), "Model"
]

report = f"""# Leaf Disease Classification - Model Comparison

## Dataset
- Training images: {cnn['training_images']:,}
- Test images: {cnn['test_images']:,}
- Number of classes: {cnn['number_of_classes']}

## Results

{markdown_table}

## Conclusion

{winner} achieved the highest macro F1-score.

MobileNetV2 used ImageNet pretrained features with a frozen
feature extractor and a trained classification head.

The custom CNN was trained from scratch.

The inference measurements were collected on the same CPU-only
machine. Actual timing can vary with system load.

The MobileNetV2 training pipeline time includes feature extraction
for training, validation and test datasets, plus classifier training.
The CNN training time measures its model.fit training stage.
"""

(EVAL / "final_comparison_report.md").write_text(
    report,
    encoding="utf-8"
)

print("\nWinner based on macro F1:", winner)
print("\nCOMPARISON COMPLETED SUCCESSFULLY!")
print("CSV:", EVAL / "model_comparison.csv")
print("Report:", EVAL / "final_comparison_report.md")
print("Graphs:", GRAPHS)
