import matplotlib.pyplot as plt
from pathlib import Path

def soc_pred_vs_actual(time, soc_actual, soc_pred, output_path, filename="soc-actual-vs-pred.png", title_suffix=""):
    fig, ax1 = plt.subplots(figsize=(10, 5))

    color1 = "#1f77b4"
    ax1.set_xlabel("Time (s)", fontsize=12)
    ax1.set_ylabel("SOC Actual", color=color1, fontsize=12)
    line1 = ax1.plot(time, soc_actual, color=color1, linewidth=2, label="Actual SoC")
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    color2 = "#ff7f0e"
    ax2.set_ylabel("SOC Predicted", color=color2, fontsize=12)
    line2 = ax2.plot(time, soc_pred, color=color2, linewidth=2, linestyle="--", label="Predicted SoC")
    ax2.tick_params(axis='y', labelcolor=color2)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right")

    title = "Actual vs Predicted SoC"
    if title_suffix:
        title += f" ({title_suffix})"
    plt.title(title, fontsize=14, fontweight="bold")

    fig.tight_layout()
    out_dir = Path(f"output/models/{output_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / filename, dpi=300)
    plt.close()
