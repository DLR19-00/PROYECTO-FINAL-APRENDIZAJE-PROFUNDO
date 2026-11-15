"""Detecta si estás en Google Colab o en VS Code (local) y arma TODAS las rutas.
Así el mismo notebook funciona para los dos entornos y para los 5 integrantes.

EN LOCAL (VS Code): TODO se guarda dentro de la carpeta del repositorio:
    <repo>/data/      datos crudos y procesados (Parquet)
    <repo>/runs/      un folder por experimento (config.json, historial.csv, pesos...)
    <repo>/mlflow/    base SQLite y artefactos de MLflow
Esas carpetas están en .gitignore, así que NO se suben a GitHub.

EN COLAB: el repo vive en /content (se borra al cerrar la sesión), así que
data/, runs/ y mlflow/ se guardan en Google Drive (carpeta proyecto_sentimiento).

Uso:
    from src.entorno import configurar_entorno
    rutas = configurar_entorno(usuario="luis")
"""
import os
import sys
import shutil
from pathlib import Path

CARPETA_PROYECTO = "proyecto_sentimiento"       # carpeta en Drive (solo Colab)
RAIZ_REPO = Path(__file__).resolve().parents[1]  # carpeta que contiene src/


def en_colab() -> bool:
    return "google.colab" in sys.modules


def configurar_entorno(usuario: str, base_local: str = None) -> dict:
    """usuario: tu nombre corto (distingue tu base SQLite de la de tus compañeros).
    base_local: (opcional, solo local) otra carpeta donde guardar todo. Si no la
    pones, se usa la carpeta del repositorio."""
    if en_colab():
        from google.colab import drive
        drive.mount("/content/drive")
        base = f"/content/drive/MyDrive/{CARPETA_PROYECTO}"
    else:
        base = base_local or str(RAIZ_REPO)

    rutas = {
        "usuario": usuario,
        "base": base,
        "datos": os.path.join(base, "data"),
        "runs": os.path.join(base, "runs"),
        "artefactos": os.path.join(base, "mlflow", f"artefactos_{usuario}"),
        # Copia de seguridad de la base SQLite (carpeta permanente)
        "db_respaldo": os.path.join(base, "mlflow", f"mlflow_{usuario}.db"),
    }
    # Base SQLite "viva": en Colab va en disco local de la sesión (más rápido y
    # sin riesgo de bloqueos de Drive); en local es la misma que el respaldo.
    rutas["db_local"] = (f"/content/mlflow_{usuario}.db" if en_colab()
                         else rutas["db_respaldo"])

    for clave in ("datos", "runs", "artefactos"):
        os.makedirs(rutas[clave], exist_ok=True)
    os.makedirs(os.path.dirname(rutas["db_respaldo"]), exist_ok=True)

    # Si la sesión de Colab es nueva, recupera tu base desde el respaldo
    if (rutas["db_local"] != rutas["db_respaldo"]
            and not os.path.exists(rutas["db_local"])
            and os.path.exists(rutas["db_respaldo"])):
        shutil.copy2(rutas["db_respaldo"], rutas["db_local"])

    print(f"Entorno: {'Colab' if en_colab() else 'Local (VS Code)'} | usuario: {usuario}")
    print(f"Todo se guarda en: {base}")
    return rutas