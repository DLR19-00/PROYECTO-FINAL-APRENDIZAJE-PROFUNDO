"""Configuración única del proyecto. TODOS los bloques importan de aquí.
Cambiar un hiperparámetro = cambiarlo aquí, una sola vez (criterio de rúbrica: reproducibilidad)."""
import os
import sys
from pathlib import Path

# IMPORTANTE: debe fijarse ANTES de importar tensorflow/transformers en cualquier módulo.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

# ---------------- Reproducibilidad ----------------
SEED = 42

# ---------------- Modelo y tokenización (especificación obligatoria) ----------------
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"
MAX_LENGTH = 128
BATCH_SIZE = 32

# ---------------- Dataset ----------------
# (nombre HF, config). Se prueban en orden hasta que uno cargue.
DATASET_CANDIDATES = [
    ("finiteautomata/amazon_reviews_multi", "es"),
    ("mteb/amazon_reviews_multi", "es"),
    ("SetFit/amazon_reviews_multi_es", None),
]
CLASS_NAMES = ["negativo", "neutral", "positivo"]
NUM_CLASSES = 3
STARS_TO_CLASS = {1: 0, 2: 0, 3: 1, 4: 2, 5: 2}
# ASUMO: 6 000 por estrella -> 30 000 en train (con 200 000 no cabe el fine-tuning en Colab gratis).
N_TRAIN_PER_STAR = 6000
# val/test: 1 000 por estrella -> 5 000 por split (se recorta si el oficial trae más).
N_EVAL_PER_STAR = 1000

# ---------------- Hiperparámetros de entrenamiento (especificación obligatoria) ----------------
LR_FEATURE_EXTRACTION = 1e-3
LR_FINE_TUNING = 2e-5
WEIGHT_DECAY = 0.01
DROPOUT_RATE = 0.3
UNFREEZE_LAST_N_LAYERS = 4
EARLY_STOPPING_PATIENCE = 2

# ---------------- Rutas ----------------
IN_COLAB = "google.colab" in sys.modules
REPO_ROOT = Path(__file__).resolve().parents[1]

# Cada integrante debe tener la carpeta compartida de Diana como ACCESO DIRECTO en "Mi unidad"
# con el nombre proyecto_final, para que la ruta sea idéntica para todos.
_default_root = (Path("/content/drive/MyDrive/proyecto_final")
                 if IN_COLAB else REPO_ROOT / "drive_local")
DRIVE_ROOT = Path(os.environ.get("PROJECT_DRIVE_ROOT", _default_root))

DATA_DIR = DRIVE_ROOT / "data" / "processed"        # npz tokenizados + class_weights + data_report
CHECKPOINT_DIR = DRIVE_ROOT / "checkpoints"          # pesos por corrida (baseline, beto_fe, beto_ft)
BACKUP_DIR = DRIVE_ROOT / "backup"                   # BackupAndRestore (reanudar tras desconexión)
RESULTS_DIR = DRIVE_ROOT / "results"                 # historiales, métricas, figuras
HISTORY_DIR = RESULTS_DIR / "history"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
REPO_RESULTS_DIR = REPO_ROOT / "results"             # copia ligera (json/png) para commitear


def ensure_dirs() -> None:
    for d in (DATA_DIR, CHECKPOINT_DIR, BACKUP_DIR, HISTORY_DIR, METRICS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
