# eda.py
import argparse, os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import load_data

def plot_histograms(df: pd.DataFrame, out_dir: Path):
    for col in df.columns:
        if df[col].dtype.kind in "biufc":
            plt.figure(figsize=(6,4))
            df[col].hist(bins=30)
            plt.title(f"Histogram: {col}")
            plt.xlabel(col); plt.ylabel("Count")
            plt.tight_layout()
            plt.savefig(out_dir / f"hist_{col}.png")
            plt.close()

def plot_corr(df: pd.DataFrame, out_dir: Path):
    corr = df.corr(numeric_only=True)
    plt.figure(figsize=(8,6))
    plt.imshow(corr, interpolation='nearest')
    plt.title("Correlation Matrix")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha='right')
    plt.yticks(range(len(corr.columns)), corr.columns)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_matrix.png")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Quick EDA for concrete dataset")
    parser.add_argument("--data", type=str, default="data/concrete.csv")
    parser.add_argument("--out", type=str, default="artifacts/eda")
    args = parser.parse_args()

    df = load_data(args.data)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    plot_histograms(df, out_dir)
    plot_corr(df, out_dir)
    print(f"EDA images saved to {out_dir}")

if __name__ == "__main__":
    main()
