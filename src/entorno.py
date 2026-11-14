"""Detecta si estás en Google Colab o en VS Code (local) y arma TODAS las rutas.
Así el mismo notebook funciona para los dos entornos y para los 5 integrantes.

Uso:
    from src.entorno import configurar_entorno
    rutas = configurar_entorno(usuario="luis")
"""
import os
import sys
import shutil

CARPETA_PROYECTO = "proyecto_sentimiento"   # carpeta compartida en Drive


def en_colab() -> bool:
    return "google.colab" in sys.modules


def configurar_entorno(usuario: str, base_local: str = None) -> dict:
    """usuario: tu nombre corto (distingue tu base SQLite de la de tus compañeros).
    base_local: en VS Code, carpeta donde guardar datos/runs. Si usas
    'Google Drive para escritorio', pon aquí la ruta de la carpeta compartida."""
    if en_colab():
        from google.colab import drive
        drive.mount("/content/drive")
        base = f"/content/drive/MyDrive/{CARPETA_PROYECTO}"
    else:
        base = base_local or os.path.join(os.path.expanduser("~"), CARPETA_PROYECTO)

    rutas = {
        "usuario": usuario,
        "base": base,
        "datos": os.path.join(base, "datos"),
        "runs": os.path.join(base, "runs"),
        "artefactos": os.path.join(base, "mlflow", f"artefactos_{usuario}"),
        # Copia de seguridad de la base SQLite (en Drive / disco permanente)
        "db_respaldo": os.path.join(base, "mlflow", f"mlflow_{usuario}.db"),
    }
    # Base SQLite "viva": en Colab va en disco local de la sesión (más rápido y
    # sin riesgo de bloqueos de Drive); en VS Code es la misma que el respaldo.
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
    print(f"Base de trabajo: {base}")
    return rutas
