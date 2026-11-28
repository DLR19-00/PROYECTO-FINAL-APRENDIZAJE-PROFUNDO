# Clasificación automática de sentimiento en reseñas en español (BETO + transfer learning)
Proyecto final · Aprendizaje Profundo · Universidad del Caribe · Prof. Ramón E. Ronzón Lavie

## Estructura
```
src/        config.py (seeds, rutas, hiperparámetros) · utils.py · data.py · models.py · train.py · metrics.py
notebooks/  00_setup_entorno · 01_datos_pipeline · 02_baseline · 03_beto_fe · 04_beto_ft · 05_evaluacion
results/    json/png ligeros (curvas, métricas) para el reporte y la exposición
reports/    reporte técnico PDF (máx. 6 págs.)
docs/       esqueleto técnico y notas
```
Los **pesos, datos tokenizados y checkpoints NO se suben a GitHub**: viven en Google Drive (`amazon_sentiment_es/`).

## Flujo de trabajo (Git)
- `main` protegida; una rama por bloque: `bloque1-datos`, `bloque2-baseline`, `bloque3-beto-fe`, `bloque4-beto-ft`, `bloque5-eval`.
- Commits pequeños; PR a `main` revisado por Luis (líder técnico). Mensaje: `bloqueN: qué cambió`.
- Contrato entre bloques: `from src.data import make_datasets` (ver docstring de `src/data.py`).
- Nunca commitear tokens. En Colab: Secrets → `GITHUB_TOKEN`.

## Reproducir
1. `notebooks/00_setup_entorno.ipynb` (instala versiones y prueba BETO en TF).
2. `notebooks/01_datos_pipeline.ipynb` (genera los `.npz` en Drive, una sola vez).
3. Notebooks 02–05 en orden. Todo usa `SEED = 42` desde `src/config.py`.

## Drive compartido (`amazon_sentiment_es/`)
```
data/processed/   train|val|test.npz, *_texts.csv, class_weights.json, data_report.json
checkpoints/      baseline/  beto_fe/  beto_ft/        (best.weights.h5)
backup/           reanudación tras desconexión de Colab
results/          history/ metrics/ figures/
```
