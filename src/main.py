from __future__ import annotations
import pandas as pd
from pathlib import Path
from data_fetch import fetch_comments, augment
from analysis import enrich_metrics, group_stats, make_plots
from io_utils import save_with_timing
from image_tools import download_lenna, show_rgb_channels

ART_DIR = Path("artifacts")

def run_pipeline() -> dict:
    ART_DIR.mkdir(exist_ok=True)
    #  API pra 500 comentários
    base = fetch_comments()
    # 500 linhas extras (total > 1000)
    df = augment(base, target_min_rows=1000)
    # métricas e estatística
    df = enrich_metrics(df)
    stats = group_stats(df)

    # salvar CSVs com medição de tempo
    elapsed_all = save_with_timing(
        {"comments_enriched": df, **{f"stats_{k}": v for k, v in stats.items()}},
        ART_DIR / "csv"
    )

    # gráficos
    make_plots(df, out_dir=str(ART_DIR))

    # baixar ou mostrar 3 camadas sintéticas
    lenna_path = download_lenna(ART_DIR / "lenna.png")
    show_rgb_channels(lenna_path)

    # relatório mínimo em parquet
    df.to_parquet(ART_DIR / "comments_enriched.parquet", index=False)

    return {
        "n_rows": len(df),
        "csv_save_seconds": elapsed_all,
        "csv_dir": str(ART_DIR / "csv"),
        "plots": ["hist_n_words.png","hist_n_chars.png","hist_avg_word_len.png","zipf.png","rgb_channels.png"],
        "lenna_downloaded": bool(lenna_path),
    }

if __name__ == "__main__":
    out = run_pipeline()
    print(out)
