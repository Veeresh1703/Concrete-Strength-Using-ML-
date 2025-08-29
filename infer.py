# infer.py
import argparse
from pathlib import Path
import pandas as pd
import joblib
from utils import load_data

FEATURES = ['cement','slag','flyash','water','superplasticizer','coarseagg','fineagg','age']

def main():
    parser = argparse.ArgumentParser(description="Batch inference for concrete strength")
    parser.add_argument("--model", type=str, required=True, help="path to best_pipeline.joblib")
    parser.add_argument("--data", type=str, required=True, help="CSV with feature columns only")
    parser.add_argument("--out", type=str, default="predictions.csv")
    args = parser.parse_args()

    pipe = joblib.load(args.model)
    df = load_data(args.data)
    if 'strength' in df.columns:
        df = df.drop(columns=['strength'])

    preds = pipe.predict(df[FEATURES])
    out_df = df.copy()
    out_df['pred_strength'] = preds
    out_path = Path(args.out)
    out_df.to_csv(out_path, index=False)
    print(f"Saved predictions to {out_path}")

if __name__ == "__main__":
    main()
