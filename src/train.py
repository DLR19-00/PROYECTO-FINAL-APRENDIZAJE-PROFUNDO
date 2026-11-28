"""Utilidades de entrenamiento COMPARTIDAS (Bloques 2, 3, 4): callbacks que persisten todo en Drive.
NO probado aún con BETO: el formato de guardado de pesos (.weights.h5) se valida en el día 1."""
from src import config


def get_callbacks(run_name: str, monitor: str = "val_loss"):
    import tensorflow as tf
    ckpt_dir = config.CHECKPOINT_DIR / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    config.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(monitor=monitor, patience=config.EARLY_STOPPING_PATIENCE,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ModelCheckpoint(str(ckpt_dir / "best.weights.h5"), monitor=monitor,
                                           save_best_only=True, save_weights_only=True, verbose=1),
        tf.keras.callbacks.CSVLogger(str(config.HISTORY_DIR / f"{run_name}.csv")),
        # Si Colab se desconecta, relanzar fit() con el mismo backup_dir reanuda desde la última época.
        tf.keras.callbacks.BackupAndRestore(str(config.BACKUP_DIR / run_name)),
    ]
