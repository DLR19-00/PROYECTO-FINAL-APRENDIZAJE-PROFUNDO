"""BLOQUE 5 (Diana): métricas, intervalos de confianza y análisis de impacto.
Todo opera sobre arrays de NumPy (no requiere GPU ni TensorFlow)."""
import numpy as np

from src import config


def confusion_matrix(y_true, y_pred, k: int = config.NUM_CLASSES) -> np.ndarray:
    """cm[i, j] = nº de ejemplos con clase real i predichos como j."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def f1_from_cm(cm: np.ndarray):
    """Devuelve (precisión, recall, F1) por clase, a partir de la matriz de confusión."""
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)      # TP / (TP + FP)
    recall = tp / np.maximum(cm.sum(axis=1), 1)         # TP / (TP + FN)
    denom = np.maximum(precision + recall, 1e-12)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / denom, 0.0)
    return precision, recall, f1


def summarize(y_true, proba, class_names=config.CLASS_NAMES) -> dict:
    """Accuracy, F1 macro, P/R/F1 por clase, ROC-AUC uno-contra-resto y matriz de confusión."""
    from sklearn.metrics import roc_auc_score
    y_true = np.asarray(y_true)
    pred = proba.argmax(axis=1)
    cm = confusion_matrix(y_true, pred)
    p, r, f1 = f1_from_cm(cm)
    pn = proba / proba.sum(axis=1, keepdims=True)         # asegura filas que suman 1
    out = {"accuracy": float(np.trace(cm) / cm.sum()),
           "f1_macro": float(f1.mean()),
           "roc_auc_ovr_macro": float(roc_auc_score(y_true, pn, multi_class="ovr", average="macro"))}
    for i, c in enumerate(class_names):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = float(p[i]), float(r[i]), float(f1[i])
    out["confusion_matrix"] = cm.tolist()
    return out


def bootstrap_f1_diff(y_true, pred_a, pred_b, n_boot: int = 1000, seed: int = config.SEED):
    """IC 95 % bootstrap PAREADO de F1macro(A) − F1macro(B). Si el IC no contiene 0, la diferencia es real."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)                        # mismo remuestreo para ambos modelos
        fa = f1_from_cm(confusion_matrix(y_true[idx], pred_a[idx]))[2].mean()
        fb = f1_from_cm(confusion_matrix(y_true[idx], pred_b[idx]))[2].mean()
        diffs[b] = fa - fb
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def expected_cost_per_review(cm: np.ndarray, cost: np.ndarray) -> float:
    """Costo medio por reseña = Σ_ij N_ij · c_ij / N, con c_ij = costo de predecir j cuando lo real es i."""
    return float((cm * cost).sum() / cm.sum())


def recall_at_k(y_true, p_neg, ks, neg_class: int = 0) -> dict:
    """Fracción de quejas reales (clase negativa) halladas al leer solo el top-k % de reseñas ordenadas por p_neg.
    Leer al azar da recall = k (línea diagonal)."""
    y_true = np.asarray(y_true)
    order = np.argsort(-np.asarray(p_neg), kind="stable")
    n_neg = max(int((y_true == neg_class).sum()), 1)
    out = {}
    for k in ks:
        top = order[: int(round(k * len(y_true)))]
        out[float(k)] = float((y_true[top] == neg_class).sum() / n_neg)
    return out


def plot_confusion_grid(cms: dict, class_names, path) -> None:
    """Matrices de confusión normalizadas por fila (= recall), con conteos anotados."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(cms), figsize=(4.4 * len(cms), 4))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        cm = np.asarray(cm)
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center",
                        color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=20)
        ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names)
        ax.set_xlabel("predicho"); ax.set_ylabel("real"); ax.set_title(name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
