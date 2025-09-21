from __future__ import annotations
import time
from pathlib import Path
import pandas as pd

def save_with_timing(df_or_mapping, path: str | Path) -> float:
    
    t0 = time.perf_counter()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(df_or_mapping, pd.DataFrame):
        # caso arquivo único
        df_or_mapping.to_csv(
            path,
            index=False,
            encoding="utf-8",
            lineterminator="\n",
        )
    else:
        # caso múltiplos arquivos: garantir diretório e iterar
        path.mkdir(parents=True, exist_ok=True)
        for name, df in df_or_mapping.items():
            out = path / f"{name}.csv"
            df.to_csv(
                out,
                index=False,
                encoding="utf-8",
                lineterminator="\n",
            )

    return time.perf_counter() - t0
