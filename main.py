# main.py
from __future__ import annotations
import argparse, os, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV
import joblib
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from utils import load_data, train_val_test_split, set_seed

console = Console()

FEATURES = ['cement','slag','flyash','water','superplasticizer','coarseagg','fineagg','age']
TARGET = 'strength'

def metrics(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2

def model_spaces(random_state=42):
    spaces = {
        "linear": (LinearRegression(), {}),
        "rf": (RandomForestRegressor(random_state=random_state), {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 2, 4],
        }),
        "gbrt": (GradientBoostingRegressor(random_state=random_state), {
            "model__n_estimators": [300, 600],
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3],
        }),
        "mlp": (MLPRegressor(random_state=random_state, max_iter=2000), {
            "model__hidden_layer_sizes": [(64,64), (128,64)],
            "model__alpha": [1e-4, 1e-3],
        }),
    }
    return spaces

def build_pipeline(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(with_mean=True, with_std=True), FEATURES)
    ], remainder="drop")
    pipe = Pipeline([("pre", pre), ("model", model)])
    return pipe

def main():
    parser = argparse.ArgumentParser(description="Concrete strength regression trainer")
    parser.add_argument("--data", type=str, default="data/concrete.csv", help="CSV with features and 'strength'")
    parser.add_argument("--out", type=str, default="artifacts", help="output dir")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", type=str, default="auto", help="comma list: linear,rf,gbrt,mlp or 'auto'")
    parser.add_argument("--cv", type=int, default=3, help="CV folds for grid search (where used)")
    args = parser.parse_args()

    set_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    console.rule("Loading data")
    df = load_data(args.data)
    if TARGET not in df.columns:
        raise ValueError("Training requires 'strength' target column in the CSV.")
    df_train, df_val, df_test = train_val_test_split(df, seed=args.seed)
    X_train, y_train = df_train[FEATURES], df_train[TARGET]
    X_val, y_val = df_val[FEATURES], df_val[TARGET]
    X_test, y_test = df_test[FEATURES], df_test[TARGET]

    spaces = model_spaces(args.seed)
    chosen = list(spaces.keys()) if args.models == "auto" else [m.strip() for m in args.models.split(",")]

    best = {"name": None, "r2": -1e9, "pipeline": None, "val_metrics": None}
    report_rows = []

    for name in chosen:
        base_model, grid = spaces[name]
        pipe = build_pipeline(base_model)
        if grid:
            gs = GridSearchCV(pipe, grid, cv=args.cv, n_jobs=-1, scoring="r2")
            gs.fit(X_train, y_train)
            pipe = gs.best_estimator_
            console.print(f"[bold]{name}[/bold] best params: {gs.best_params_}")
        else:
            pipe.fit(X_train, y_train)

        # Validate
        y_val_pred = pipe.predict(X_val)
        rmse, mae, r2 = metrics(y_val, y_val_pred)
        report_rows.append((name, "val", rmse, mae, r2))

        if r2 > best["r2"]:
            best = {"name": name, "r2": r2, "pipeline": pipe, "val_metrics": (rmse, mae, r2)}

    console.rule(f"Best on validation: {best['name']} (R²={best['r2']:.4f})")

    # Test the best
    y_test_pred = best["pipeline"].predict(X_test)
    rmse, mae, r2 = metrics(y_test, y_test_pred)
    report_rows.append((best["name"], "test", rmse, mae, r2))

    # Save pipeline and a small report
    model_path = out / "best_pipeline.joblib"
    joblib.dump(best["pipeline"], model_path)
    report = {
        "best_model": best["name"],
        "val_metrics": {"rmse": best["val_metrics"][0], "mae": best["val_metrics"][1], "r2": best["val_metrics"][2]},
        "test_metrics": {"rmse": rmse, "mae": mae, "r2": r2},
        "features": FEATURES,
        "target": TARGET,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    # Console table
    table = Table(title="Validation/Test Metrics")
    table.add_column("Model")
    table.add_column("Split")
    table.add_column("RMSE")
    table.add_column("MAE")
    table.add_column("R²")
    for row in report_rows:
        table.add_row(row[0], row[1], f"{row[2]:.4f}", f"{row[3]:.4f}", f"{row[4]:.4f}")
    console.print(table)
    console.print("Saved:", model_path, out / "report.json")

if __name__ == "__main__":
    main()
