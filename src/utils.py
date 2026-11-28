"""Utilidades compartidas: semillas, guardado de resultados y figuras."""
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np

from src import config


def set_seed(seed: int = config.SEED) -> None:
    """Fija seed en random, numpy y tensorflow (+ PYTHONHASHSEED). Llamar al inicio de CADA notebook."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)


def save_json(obj, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)
    return path


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_history(history, run_name: str) -> Path:
    """Guarda history.history (loss, val_loss, ...) de Keras como JSON en Drive."""
    return save_json({k: [float(x) for x in v] for k, v in history.history.items()},
                     config.HISTORY_DIR / f"{run_name}.json")


def plot_history(history_dict: dict, run_name: str, keys=("loss", "accuracy")) -> Path:
    """Curvas de aprendizaje train vs val (insumo del diagnóstico de sesgo/varianza)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 3.6))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        if k in history_dict:
            ax.plot(history_dict[k], label=f"train {k}")
        if f"val_{k}" in history_dict:
            ax.plot(history_dict[f"val_{k}"], label=f"val {k}")
        ax.set_xlabel("época"); ax.set_ylabel(k); ax.set_title(f"{run_name}: {k}")
        ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    out = config.FIGURES_DIR / f"{run_name}_curvas.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def export_results_to_repo() -> int:
    """Copia json/png/csv ligeros de Drive -> repo/results para commitearlos (los pesos NO)."""
    n = 0
    for sub in ("history", "metrics", "figures"):
        src_dir = config.RESULTS_DIR / sub
        if not src_dir.exists():
            continue
        dst_dir = config.REPO_RESULTS_DIR / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        for p in src_dir.iterdir():
            if p.suffix.lower() in {".json", ".png", ".csv"}:
                shutil.copy2(p, dst_dir / p.name)
                n += 1
    return n
