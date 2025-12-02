# compare_results.py
# Developed by: <Member 4 - Put your name here>
# Module: Integration, Visualization & Comparison
#
# Usage:
#   python compare_results.py
#
# This script loads:
#   - cooling_dataset.csv        (full generated dataset)
#   - final_results.csv          (NSGA-II Pareto front)
#   - pareto_ranked_by_fuzzy.csv (Pareto solutions with fuzzy quality score)
#
# It produces:
#   - pareto_3d.png              (3D Pareto front: Heat vs Pressure vs Weight)
#   - pareto_2d_hp.png           (2D Heat vs Pressure)
#   - pareto_2d_hw.png           (2D Heat vs Weight)
#   - top_fuzzy_bar.png          (Top-10 fuzzy-ranked designs bar chart)
#   - pareto_vs_dataset.png      (Pareto points over full dataset scatter)
#
# And prints a short summary and the top 10 fuzzy-ranked rows to console.

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # registers 3D projection

# ---- Config ----
DATASET_CSV = "cooling_dataset.csv"
PARETO_CSV = "final_results.csv"
FUZZY_CSV = "pareto_ranked_by_fuzzy.csv"
OUTPUT_DIR = "compare_results_outputs"
TOP_N = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_csv(path):
    if not os.path.isfile(path):
        print(f"ERROR: Required file not found: {path}")
        sys.exit(1)
    return pd.read_csv(path)

def safe_column_names(df):
    # normalize column names for case / spacing differences
    cols = {c: c.strip() for c in df.columns}
    df = df.rename(columns=cols)
    return df

# Load files
dataset = load_csv(DATASET_CSV)
pareto = load_csv(PARETO_CSV)
fuzzy = load_csv(FUZZY_CSV)

dataset = safe_column_names(dataset)
pareto = safe_column_names(pareto)
fuzzy = safe_column_names(fuzzy)

# Determine column names (flexible)
# Common expected columns:
#   Heat_Transfer_W, Pressure_Drop_Pa, Weight_kg
possible_heat = [c for c in dataset.columns if "heat" in c.lower()]
possible_pressure = [c for c in dataset.columns if "pressure" in c.lower() or "press" in c.lower()]
possible_weight = [c for c in dataset.columns if "weight" in c.lower()]

if not (possible_heat and possible_pressure and possible_weight):
    print("ERROR: Could not detect required objective columns in the CSVs.")
    print("Found columns (dataset):", list(dataset.columns))
    sys.exit(1)

heat_col = possible_heat[0]
press_col = possible_pressure[0]
weight_col = possible_weight[0]

print(f"Using columns: Heat='{heat_col}', Pressure='{press_col}', Weight='{weight_col}'\n")

# Ensure numeric
for df in (dataset, pareto, fuzzy):
    for col in (heat_col, press_col, weight_col):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

# Basic console summaries
print("=== Dataset summary ===")
print(f"Total dataset rows: {len(dataset)}")
print(dataset[[heat_col, press_col, weight_col]].describe().round(3))
print("\n=== Pareto (NSGA-II) summary ===")
print(f"Pareto solutions: {len(pareto)}")
print(pareto[[heat_col, press_col, weight_col]].describe().round(3))
print("\n=== Fuzzy-ranked Pareto summary ===")
print(f"Fuzzy-ranked entries: {len(fuzzy)}")
if 'quality' in fuzzy.columns:
    quality_col = 'quality'
elif any('score' in c.lower() for c in fuzzy.columns):
    quality_col = [c for c in fuzzy.columns if 'score' in c.lower()][0]
else:
    # maybe fuzzy used 'quality_score' or similar; try to detect numeric extra column
    extra_cols = [c for c in fuzzy.columns if c not in pareto.columns]
    quality_col = extra_cols[0] if extra_cols else None

if quality_col:
    print(f"Detected fuzzy score column: '{quality_col}'")
    fuzzy[quality_col] = pd.to_numeric(fuzzy[quality_col], errors="coerce")
    print(fuzzy[[heat_col, press_col, weight_col, quality_col]].describe().round(3))
else:
    print("No explicit fuzzy score column detected. Will still proceed to plot top rows if present.")

# Print top fuzzy-ranked rows for quick demo
print(f"\nTop {TOP_N} fuzzy-ranked designs (if available):")
if quality_col and quality_col in fuzzy.columns:
    top = fuzzy.sort_values(by=quality_col, ascending=False).head(TOP_N)
    print(top[[heat_col, press_col, weight_col, quality_col]].to_string(index=False))
else:
    print("Quality/score column not found — showing first rows of fuzzy file instead:")
    print(fuzzy.head(TOP_N).to_string(index=False))

# ---- PLOTTING ----

def plot_3d_pareto(pareto_df):
    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection='3d')
    x = pareto_df[heat_col]
    y = pareto_df[press_col]
    z = pareto_df[weight_col]
    sc = ax.scatter(x, y, z, s=40, depthshade=True)
    ax.set_xlabel('Heat (W)')
    ax.set_ylabel('Pressure (Pa)')
    ax.set_zlabel('Weight (kg)')
    ax.set_title('Pareto Front (3D): Heat vs Pressure vs Weight')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "pareto_3d.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved:", out)

def plot_2d_projections(pareto_df):
    # Heat vs Pressure
    fig, ax = plt.subplots(figsize=(7,5))
    ax.scatter(dataset[heat_col], dataset[press_col], s=8, alpha=0.15, label='Dataset')
    ax.scatter(pareto_df[heat_col], pareto_df[press_col], s=40, label='Pareto', edgecolors='k')
    ax.set_xlabel('Heat (W)')
    ax.set_ylabel('Pressure (Pa)')
    ax.set_title('Heat vs Pressure (Pareto over dataset)')
    ax.legend()
    plt.tight_layout()
    out1 = os.path.join(OUTPUT_DIR, "pareto_2d_hp.png")
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    print("Saved:", out1)

    # Heat vs Weight
    fig, ax = plt.subplots(figsize=(7,5))
    ax.scatter(dataset[heat_col], dataset[weight_col], s=8, alpha=0.15, label='Dataset')
    ax.scatter(pareto_df[heat_col], pareto_df[weight_col], s=40, label='Pareto', edgecolors='k')
    ax.set_xlabel('Heat (W)')
    ax.set_ylabel('Weight (kg)')
    ax.set_title('Heat vs Weight (Pareto over dataset)')
    ax.legend()
    plt.tight_layout()
    out2 = os.path.join(OUTPUT_DIR, "pareto_2d_hw.png")
    fig.savefig(out2, dpi=150)
    plt.close(fig)
    print("Saved:", out2)

def plot_top_fuzzy_bar(fuzzy_df, score_col):
    if score_col is None or score_col not in fuzzy_df.columns:
        print("Skipping fuzzy bar plot: no score column found.")
        return
    top = fuzzy_df.sort_values(by=score_col, ascending=False).head(10)
    labels = top.index.astype(str)
    scores = top[score_col].values
    fig, ax = plt.subplots(figsize=(8,5))
    ax.barh(range(len(scores))[::-1], scores, align='center')
    ax.set_yticks(range(len(scores)))
    ax.set_yticklabels([f"idx {i}" for i in top.index[::-1]])
    ax.set_xlabel('Fuzzy Quality Score')
    ax.set_title('Top 10 Fuzzy-Ranked Pareto Solutions')
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "top_fuzzy_bar.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved:", out)

def plot_pareto_vs_dataset_scatter(dataset_df, pareto_df):
    fig, ax = plt.subplots(figsize=(7,5))
    ax.scatter(dataset_df[heat_col], dataset_df[press_col], s=6, alpha=0.12, label='Dataset')
    ax.scatter(pareto_df[heat_col], pareto_df[press_col], s=50, c='red', marker='x', label='Pareto')
    ax.set_xlabel('Heat (W)')
    ax.set_ylabel('Pressure (Pa)')
    ax.set_title('Pareto Points highlighted over Dataset')
    ax.legend()
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "pareto_vs_dataset.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved:", out)

# Call plotting funcs
plot_3d_pareto(pareto)
plot_2d_projections(pareto)
plot_pareto_vs_dataset_scatter(dataset, pareto)
plot_top_fuzzy_bar(fuzzy, quality_col if quality_col in fuzzy.columns else None)

print("\nAll plots saved in folder:", OUTPUT_DIR)
print("Open the PNG files to show graphs during evaluation.")
