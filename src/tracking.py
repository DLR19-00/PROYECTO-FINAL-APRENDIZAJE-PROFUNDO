"""Registro de experimentos: MLflow (guarda en SQLite) + W&B (opcional) + archivos.

Por cada entrenamiento se guarda:
  - config.json        -> semillas e hiperparámetros
  - historial.csv      -> pérdida/métricas por época (curvas de aprendizaje)
  - mejor_modelo.weights.h5 -> pesos de la mejor época
  - tb/                -> TensorBoard
  - SQLite (MLflow)    -> parámetros, métricas por época, tiempos, usuario
  - W&B (opcional)     -> panel en la nube compartido por el equipo

Uso:
    carpeta, callbacks = iniciar_experimento(rutas, "sentimiento", "mlp_v1", config)
    model.fit(..., callbacks=callbacks)
    finalizar_experimento(carpeta, rutas, resultados={"f1_macro": 0.71})
"""
import os
import json
import shutil
import sqlite3
import datetime
from pathlib import Path

import mlflow
import tensorflow as tf


def respaldar_db(rutas: dict):
    """Copia la base SQLite a Drive (solo si trabajan en rutas distintas)."""
    if rutas["db_local"] != rutas["db_respaldo"] and os.path.exists(rutas["db_local"]):
        shutil.copy2(rutas["db_local"], rutas["db_respaldo"])


class RegistroEpocas(tf.keras.callbacks.Callback):
    """Al terminar cada época: manda las métricas a MLflow (SQLite) y a W&B,
    y respalda la base en Drive para no perder nada si Colab se desconecta."""

    def __init__(self, rutas, usar_wandb=False):
        super().__init__()
        self.rutas = rutas
        self.usar_wandb = usar_wandb

    def on_epoch_end(self, epoch, logs=None):
        limpio = {k: float(v) for k, v in (logs or {}).items()}
        mlflow.log_metrics(limpio, step=epoch)
        if self.usar_wandb:
            import wandb
            wandb.log(limpio, step=epoch)
        respaldar_db(self.rutas)


def iniciar_experimento(rutas, nombre_experimento, nombre_run, config,
                        usar_wandb=False, wandb_proyecto="proyecto-sentimiento",
                        paciencia=3):
    """Crea el experimento y devuelve (carpeta_del_run, lista_de_callbacks)."""
    # Si quedó un experimento abierto (celda repetida o error previo), se cierra
    if mlflow.active_run() is not None:
        mlflow.end_run(status="KILLED")

    fecha = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    carpeta = os.path.join(rutas["runs"], f"{nombre_run}_{fecha}")
    os.makedirs(carpeta, exist_ok=True)

    # 1) config.json (reproducibilidad)
    with open(os.path.join(carpeta, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # 2) MLflow apuntando a SQLite
    mlflow.set_tracking_uri("sqlite:///" + Path(rutas["db_local"]).as_posix())
    if mlflow.get_experiment_by_name(nombre_experimento) is None:
        mlflow.create_experiment(
            nombre_experimento,
            artifact_location=Path(rutas["artefactos"]).resolve().as_uri())
    mlflow.set_experiment(nombre_experimento)
    mlflow.start_run(run_name=f"{nombre_run}_{fecha}")
    mlflow.log_params(config)
    mlflow.set_tag("usuario", rutas["usuario"])

    # 3) W&B opcional (pide login la primera vez: wandb.login())
    if usar_wandb:
        import wandb
        wandb.init(project=wandb_proyecto,
                   name=f"{rutas['usuario']}-{nombre_run}", config=config)

    callbacks = [
        tf.keras.callbacks.CSVLogger(os.path.join(carpeta, "historial.csv")),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(carpeta, "mejor_modelo.weights.h5"),
            monitor="val_loss", save_best_only=True, save_weights_only=True),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=paciencia, restore_best_weights=True),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(carpeta, "tb")),
        RegistroEpocas(rutas, usar_wandb=usar_wandb),
    ]
    return carpeta, callbacks


def finalizar_experimento(carpeta, rutas, resultados=None, usar_wandb=False):
    """Cierra el run. 'resultados': dict con métricas finales (F1, AUC, etc.)."""
    if resultados:
        mlflow.log_metrics({k: float(v) for k, v in resultados.items()})
    # Solo archivos livianos como artefactos (los pesos se quedan en la carpeta)
    for nombre in ("config.json", "historial.csv"):
        ruta = os.path.join(carpeta, nombre)
        if os.path.exists(ruta):
            mlflow.log_artifact(ruta)
    mlflow.end_run()
    if usar_wandb:
        import wandb
        wandb.finish()
    respaldar_db(rutas)
    print(f"Experimento guardado en: {carpeta}")


def tabla_metricas(rutas):
    """Lee TODAS las métricas por época directo de SQLite -> DataFrame de pandas.
    Útil para dibujar curvas de aprendizaje y comparar MLP vs BETO."""
    import pandas as pd
    con = sqlite3.connect(rutas["db_local"])
    df = pd.read_sql(
        "SELECT run_uuid, key, value, step FROM metrics ORDER BY run_uuid, key, step",
        con)
    con.close()
    return df