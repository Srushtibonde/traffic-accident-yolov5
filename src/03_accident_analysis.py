"""
03_accident_analysis.py
------------------------
Analyses how autonomous vehicles interpret visual data to assess
traffic accident risk from YOLOv5 detection outputs.

This script:
1. Analyses detection patterns across scene conditions
2. Identifies high-risk scenarios from object co-occurrence
3. Evaluates model performance across weather/lighting conditions
4. Produces risk heatmaps and scenario analysis plots

Usage:
    python src/03_accident_analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROCESSED_DIR = os.path.join("data",    "processed")
FIG_DIR       = os.path.join("outputs", "figures")
REPORT_DIR    = os.path.join("outputs", "reports")
os.makedirs(FIG_DIR,    exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

PALETTE = {
    "primary":   "#1f4e79",
    "secondary": "#2e75b6",
    "danger":    "#c00000",
    "warning":   "#ed7d31",
    "safe":      "#70ad47",
    "neutral":   "#a9a9a9",
}

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.labelsize":    11,
    "axes.titlesize":    12,
    "figure.dpi":        150,
})


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data():
    print("[1/6] Loading detection results and annotations …")
    det  = pd.read_csv(os.path.join(PROCESSED_DIR, "detection_results.csv"))
    ann  = pd.read_csv(os.path.join(PROCESSED_DIR, "bdd100k_sample_annotations.csv"))
    df   = det.merge(ann[["image_id", "n_pedestrians", "n_vehicles"]],
                     on="image_id", how="left")
    print(f"      {len(df):,} images loaded.")
    return df


# ---------------------------------------------------------------------------
# Plot 1 – Detection count by scene condition
# ---------------------------------------------------------------------------

def plot_detections_by_condition(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("YOLOv5 Detections by Scene Condition",
                 fontsize=13, fontweight="bold")

    # By time of day
    tod_avg = df.groupby("time_of_day")["n_detected"].mean().sort_values()
    colours = [PALETTE["danger"] if v == tod_avg.max()
               else PALETTE["secondary"] for v in tod_avg.values]
    axes[0].barh(tod_avg.index, tod_avg.values, color=colours,
                 edgecolor="white", linewidth=0.8)
    axes[0].set_title("Avg Detections – Time of Day")
    axes[0].set_xlabel("Avg Objects Detected")

    # By weather
    w_avg = df.groupby("weather")["n_detected"].mean().sort_values()
    colours2 = [PALETTE["danger"] if v == w_avg.min()
                else PALETTE["secondary"] for v in w_avg.values]
    axes[1].barh(w_avg.index, w_avg.values, color=colours2,
                 edgecolor="white", linewidth=0.8)
    axes[1].set_title("Avg Detections – Weather")
    axes[1].set_xlabel("Avg Objects Detected")

    plt.tight_layout()
    _save("detections_by_condition.png")


# ---------------------------------------------------------------------------
# Plot 2 – Risk score distribution
# ---------------------------------------------------------------------------

def plot_risk_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Accident Risk Score Analysis", fontsize=13, fontweight="bold")

    # Risk score histogram
    risk_counts = df["risk_score"].value_counts().sort_index()
    risk_colours = [PALETTE["safe"], PALETTE["safe"], PALETTE["warning"],
                    PALETTE["warning"], PALETTE["danger"], PALETTE["danger"]]
    axes[0].bar(risk_counts.index, risk_counts.values,
                color=risk_colours[:len(risk_counts)],
                edgecolor="white", linewidth=0.8)
    axes[0].set_title("Risk Score Distribution")
    axes[0].set_xlabel("Risk Score (0 = Safe, 5 = High Risk)")
    axes[0].set_ylabel("Number of Scenes")

    # High risk by weather
    hr_weather = df.groupby("weather")["high_risk"].mean() * 100
    hr_weather = hr_weather.sort_values(ascending=False)
    colours3 = [PALETTE["danger"] if v >= hr_weather.median()
                else PALETTE["secondary"] for v in hr_weather.values]
    axes[1].bar(hr_weather.index, hr_weather.values,
                color=colours3, edgecolor="white", linewidth=0.8)
    axes[1].set_title("% High-Risk Scenes by Weather")
    axes[1].set_xlabel("Weather Condition")
    axes[1].set_ylabel("% High Risk")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    _save("risk_distribution.png")


# ---------------------------------------------------------------------------
# Plot 3 – Risk heatmap (weather × time of day)
# ---------------------------------------------------------------------------

def plot_risk_heatmap(df: pd.DataFrame):
    pivot = df.pivot_table(
        values="risk_score",
        index="weather",
        columns="time_of_day",
        aggfunc="mean"
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn_r",
                linewidths=0.5, ax=ax, vmin=0, vmax=5,
                annot_kws={"size": 10})
    ax.set_title("Average Risk Score – Weather × Time of Day",
                 fontweight="bold", pad=15)
    ax.set_xlabel("Time of Day")
    ax.set_ylabel("Weather Condition")
    plt.tight_layout()
    _save("risk_heatmap.png")


# ---------------------------------------------------------------------------
# Plot 4 – Detection performance by condition (precision proxy)
# ---------------------------------------------------------------------------

def plot_performance_by_condition(df: pd.DataFrame):
    # Detection rate = n_detected / n_gt (higher = better recall)
    df = df.copy()
    df["detection_rate"] = df["n_detected"] / df["n_gt"].replace(0, 1)
    df["detection_rate"] = df["detection_rate"].clip(0, 2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("YOLOv5 Detection Rate by Scene Condition",
                 fontsize=13, fontweight="bold")

    tod_rate = df.groupby("time_of_day")["detection_rate"].mean()
    axes[0].bar(tod_rate.index, tod_rate.values,
                color=PALETTE["secondary"], edgecolor="white")
    axes[0].axhline(1.0, color="black", linestyle="--",
                    linewidth=1, label="Perfect recall")
    axes[0].set_title("Detection Rate – Time of Day")
    axes[0].set_ylabel("Detection Rate (1.0 = Perfect)")
    axes[0].legend(fontsize=9)

    w_rate = df.groupby("weather")["detection_rate"].mean()
    axes[1].bar(w_rate.index, w_rate.values,
                color=PALETTE["primary"], edgecolor="white")
    axes[1].axhline(1.0, color="black", linestyle="--",
                    linewidth=1, label="Perfect recall")
    axes[1].set_title("Detection Rate – Weather")
    axes[1].set_ylabel("Detection Rate")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    _save("detection_rate_by_condition.png")


# ---------------------------------------------------------------------------
# Plot 5 – Per-class detection metrics
# ---------------------------------------------------------------------------

def plot_per_class_metrics():
    path = os.path.join(REPORT_DIR, "detection_metrics.csv")
    if not os.path.exists(path):
        print("  [skip] detection_metrics.csv not found.")
        return

    df = pd.read_csv(path).sort_values("f1", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    x     = np.arange(len(df))
    width = 0.28
    ax.barh(x - width, df["precision"], width,
            label="Precision", color=PALETTE["secondary"])
    ax.barh(x,         df["recall"],    width,
            label="Recall",    color=PALETTE["warning"])
    ax.barh(x + width, df["f1"],        width,
            label="F1 Score",  color=PALETTE["primary"])
    ax.set_yticks(x)
    ax.set_yticklabels(df["category"])
    ax.set_title("YOLOv5 Per-Class Detection Metrics",
                 fontweight="bold")
    ax.set_xlabel("Score")
    ax.legend(fontsize=9)
    ax.axvline(0.5, color="grey", linestyle="--",
               linewidth=0.8, alpha=0.5)
    plt.tight_layout()
    _save("per_class_metrics.png")


# ---------------------------------------------------------------------------
# Plot 6 – Pedestrian & vehicle co-occurrence risk
# ---------------------------------------------------------------------------

def plot_cooccurrence_risk(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 6))

    scatter = ax.scatter(
        df["n_vehicles"], df["n_pedestrians"],
        c=df["risk_score"], cmap="RdYlGn_r",
        s=40, alpha=0.7, vmin=0, vmax=5,
        edgecolors="white", linewidth=0.3
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Risk Score", fontsize=10)

    ax.set_title("Pedestrian–Vehicle Co-occurrence vs Risk Score",
                 fontweight="bold")
    ax.set_xlabel("Number of Vehicles Detected")
    ax.set_ylabel("Number of Pedestrians Detected")
    plt.tight_layout()
    _save("cooccurrence_risk.png")


# ---------------------------------------------------------------------------
# Save summary report
# ---------------------------------------------------------------------------

def save_summary_report(df: pd.DataFrame):
    summary = {
        "total_images":       int(len(df)),
        "avg_detections":     float(round(df["n_detected"].mean(), 2)),
        "avg_risk_score":     float(round(df["risk_score"].mean(), 2)),
        "pct_high_risk":      float(round(df["high_risk"].mean() * 100, 1)),
        "highest_risk_weather":   str(df.groupby("weather")["risk_score"].mean().idxmax()),
        "highest_risk_time":      str(df.groupby("time_of_day")["risk_score"].mean().idxmax()),
        "lowest_detection_weather": str(df.groupby("weather")["n_detected"].mean().idxmin()),
    }
    import json
    path = os.path.join(REPORT_DIR, "accident_analysis_summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"      Summary saved → {path}")
    print(f"\n  Key Findings:")
    for k, v in summary.items():
        print(f"    {k}: {v}")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _save(filename: str):
    path = os.path.join(FIG_DIR, filename)
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Traffic Accident YOLOv5 – Accident Analysis")
    print("=" * 60)
    df = load_data()

    print("\n[2/6] Detections by condition …")
    plot_detections_by_condition(df)

    print("[3/6] Risk distribution …")
    plot_risk_distribution(df)

    print("[4/6] Risk heatmap …")
    plot_risk_heatmap(df)

    print("[5/6] Performance by condition …")
    plot_performance_by_condition(df)
    plot_per_class_metrics()

    print("[6/6] Co-occurrence risk …")
    plot_cooccurrence_risk(df)
    save_summary_report(df)

    print("\nAccident analysis complete.\n")


if __name__ == "__main__":
    main()
