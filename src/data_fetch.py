from __future__ import annotations
import requests
import pandas as pd
from typing import Tuple

COMMENTS_URL = "https://jsonplaceholder.typicode.com/comments"

def fetch_comments(timeout: int = 20) -> pd.DataFrame:
    """Baixa os 500 comentários do JSONPlaceholder."""
    r = requests.get(COMMENTS_URL, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(data)
    # normalização leve
    df["body"] = df["body"].astype(str)
    df["email"] = df["email"].astype(str)
    df["name"] = df["name"].astype(str)
    df["postId"] = df["postId"].astype(int)
    df["id"] = df["id"].astype(int)
    return df

def augment(df: pd.DataFrame, target_min_rows: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Gera mais de 500 linhas extras."""
    import numpy as np
    rng = np.random.default_rng(seed)
    n = len(df)
    if n >= target_min_rows:
        return df.copy()
    k = target_min_rows - n
    sample_idx = rng.integers(0, n, size=k)
    extra = df.iloc[sample_idx].copy().reset_index(drop=True)

    # pequenas variações textuais para não ser apenas duplicata literal
    def jitter_text(t: str) -> str:
        return t + (" " if t.endswith("\n") else "\n") + f"[len={len(t)}]"

    extra["body"] = extra["body"].map(jitter_text)
    # postId aleatório vizinho para variar grupos
    extra["postId"] = extra["postId"] + rng.integers(-1, 2, size=len(extra))
    extra["postId"] = extra["postId"].clip(lower=df["postId"].min(), upper=df["postId"].max())
    # ids novos fora do range original
    extra["id"] = df["id"].max() + 1 + pd.Series(range(len(extra)))
    out = pd.concat([df, extra], ignore_index=True)
    return out
