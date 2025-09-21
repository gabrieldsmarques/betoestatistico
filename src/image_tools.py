from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import requests

LENNA_URL = "https://upload.wikimedia.org/wikipedia/en/7/7d/Lenna_%28test_image%29.png"

def download_lenna(dst: str | Path = "artifacts/lenna.png", timeout: int = 20) -> Path | None:
    """Tenta baixar a Lenna; devolve caminho se ok, senão None."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(LENNA_URL, timeout=timeout)
        r.raise_for_status()
        dst.write_bytes(r.content)
        return dst
    except Exception:
        return None

def show_rgb_channels(img_path: str | Path | None) -> None:
    """
    Se `img_path` existir, plota imagem e canais R/G/B.
    Se não baixou, cria matriz sintética e mostra as 3 camadas.
    """
    if img_path and Path(img_path).exists():
        import matplotlib.image as mpimg
        img = mpimg.imread(img_path)
        title_prefix = "Lenna"
    else:
        # matriz sintética 256x256x3 pra ilustrar camadas
        x = np.linspace(0, 1, 256)
        y = np.linspace(0, 1, 256)
        X, Y = np.meshgrid(x, y)
        R = X
        G = Y
        B = 1 - (X + Y)/2
        img = np.stack([R, G, B], axis=-1)
        title_prefix = "Sintético"

    # subplots apenas quando executado localmente
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    axes[0].imshow(img)
    axes[0].set_title(f"{title_prefix} (RGB)")
    axes[1].imshow(img[..., 0], cmap="gray")
    axes[1].set_title("Canal R")
    axes[2].imshow(img[..., 1], cmap="gray")
    axes[2].set_title("Canal G")
    axes[3].imshow(img[..., 2], cmap="gray")
    axes[3].set_title("Canal B")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    plt.savefig("artifacts/rgb_channels.png")
    plt.close(fig)
