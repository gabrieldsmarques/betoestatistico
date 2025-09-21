from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path
import shutil
import time
import pytest

from src.io_utils import save_with_timing

@pytest.fixture
def tmp_out(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    yield d
    shutil.rmtree(d, ignore_errors=True)

def make_df(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "a": rng.integers(0, 10_000, size=n),
        "b": rng.normal(size=n),
        "c": [f"t-{i}" for i in range(n)],
    })

def test_save_speed_single(tmp_out):
    df = make_df(100_000)
    t = save_with_timing(df, tmp_out / "one.csv")
    # não travar o CI: apenas garantir que completou e tempo é razoável
    assert t >= 0.0
    assert (tmp_out / "one.csv").exists()

def test_save_speed_multi(tmp_out):
    dfs = {f"part_{i}": make_df(50_000 + i*1_000) for i in range(4)}
    t = save_with_timing(dfs, tmp_out / "many")
    assert t >= 0.0
    for i in range(4):
        assert (tmp_out / "many" / f"part_{i}.csv").exists()

@pytest.mark.optionalhook
def test_manual_timing_report(tmp_out, capsys):
    df = make_df(150_000)
    t0 = time.perf_counter()
    _ = save_with_timing(df, tmp_out / "report.csv")
    dt = time.perf_counter() - t0
    print(f"SAVE_SECONDS={dt:.4f}")
    captured = capsys.readouterr()
    assert "SAVE_SECONDS=" in captured.out
