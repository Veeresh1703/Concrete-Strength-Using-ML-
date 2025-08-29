# utils.py
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Dict, Tuple
import re
import random
import os

def set_seed(seed: int = 42):
    import torch  # optional; if not installed, ignore
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

# Known UCI names -> canonical
COLUMN_MAP = {
    # UCI typical names
    r'cement': 'cement',
    r'blast.*slag|slag': 'slag',
    r'fly.*ash|flyash': 'flyash',
    r'water': 'water',
    r'superplasticizer|super.*plastic': 'superplasticizer',
    r'coarse.*aggregate|coarse.*agg': 'coarseagg',
    r'fine.*aggregate|fine.*agg': 'fineagg',
    r'age': 'age',
    r'compressive.*strength|strength.*mpa|csmpa': 'strength',
}

def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = []
    for c in df.columns:
        c_clean = re.sub(r'\s+', ' ', c.strip().lower())
        c_clean = c_clean.replace('(component 1)', '').replace('(component 2)', '').replace('(component 3)','')
        c_clean = c_clean.replace('(component 4)', '').replace('(kg in a m^3 mixture)', '')
        c_clean = c_clean.replace('(mpa, megapascals)', '').replace('(', '').replace(')', '')
        c_clean = c_clean.replace('/', ' ').replace(',', ' ').replace('-', ' ')
        c_clean = re.sub(r'\s+', ' ', c_clean).strip()
        mapped = None
        for pat, target in COLUMN_MAP.items():
            if re.search(pat, c_clean):
                mapped = target
                break
        new_cols.append(mapped if mapped else c_clean)
    df = df.copy()
    df.columns = new_cols
    return df

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = canonicalize_columns(df)
    # minimal check
    expected = {'cement','slag','flyash','water','superplasticizer','coarseagg','fineagg','age'}
    if not expected.issubset(set(df.columns)):
        raise ValueError(f"Missing required columns. Found: {list(df.columns)}")
    if 'strength' not in df.columns:
        # OK for inference; training requires it
        pass
    return df

def train_val_test_split(df: pd.DataFrame, val_ratio=0.15, test_ratio=0.15, seed=42):
    from sklearn.model_selection import train_test_split
    rest_ratio = 1.0 - test_ratio
    df_rest, df_test = train_test_split(df, test_size=test_ratio, random_state=seed)
    rel_val = val_ratio / rest_ratio
    df_train, df_val = train_test_split(df_rest, test_size=rel_val, random_state=seed)
    return df_train, df_val, df_test
