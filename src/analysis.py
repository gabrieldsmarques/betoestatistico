from __future__ import annotations
import pandas as pd
import numpy as np
from collections import Counter
from typing import Dict

def enrich_metrics(df: pd.DataFrame) -> pd.DataFrame:
    
    s = df["body"].fillna("")
    df = df.copy()
    df["n_chars"] = s.str.len()
    df["n_lines"] = s.str.count(r"\n") + 1
    df["n_words"] = s.str.split().map(len)
    df["avg_word_len"] = s.str.split().map(lambda ws: np.mean([len(w) for w in ws]) if ws else 0.0)
    df["email_domain"] = df["email"].str.split("@").str[-1].str.lower()
    return df

def group_stats(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:

    # visão geral
    overall = df[["n_chars","n_words","avg_word_len"]].describe().T
    overall["iqr"] = overall["75%"] - overall["25%"]

    # por postId
    by_post = (
        df.groupby("postId")
          .agg(n=("id","count"),
               n_words_mean=("n_words","mean"),
               n_words_std=("n_words","std"),
               n_chars_mean=("n_chars","mean"),
               avg_word_len_mean=("avg_word_len","mean"))
          .sort_values("n", ascending=False)
    )

    # domínios de email
    by_domain = (
        df.groupby("email_domain")
          .size().rename("count").sort_values(ascending=False)
          .to_frame()
    )

    # palavras mais frequentes
    words = Counter(w.strip(".,;:!?()[]{}\"'").lower()
                    for txt in df["body"]
                    for w in str(txt).split()
                    if w.strip())
    top_words = pd.DataFrame(words.most_common(50), columns=["word","freq"])

    return {
        "overall": overall,
        "by_post": by_post,
        "by_domain": by_domain,
        "top_words": top_words,
    }

def make_plots(df: pd.DataFrame, out_dir: str = "artifacts") -> None:
    """Histogramas e curvas com matplotlib; salvo em PNG pra reprodutibilidade."""
    import os
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    for col in ["n_words", "n_chars", "avg_word_len"]:
        plt.figure()
        df[col].plot(kind="hist", bins=30, title=f"Distribuição de {col}")
        plt.xlabel(col)
        plt.ylabel("Frequência")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/hist_{col}.png")
        plt.close()

    # curva de Zipf sobre o vocabulário
    from numpy import log10
    word_counts = df["body"].str.lower().str.replace(r"[^a-z0-9á-úà-ùâ-ûãõç ]", " ", regex=True).str.split()
    counts = Counter([w for ws in word_counts for w in (ws or [])])
    freqs = np.array(sorted(counts.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freqs)+1, dtype=float)
    if len(freqs) > 0:
        plt.figure()
        plt.loglog(ranks, freqs)
        plt.title("Curva de Zipf (log-log)")
        plt.xlabel("Rank")
        plt.ylabel("Frequência")
        plt.tight_layout()
        plt.savefig(f"{out_dir}/zipf.png")
        plt.close()
