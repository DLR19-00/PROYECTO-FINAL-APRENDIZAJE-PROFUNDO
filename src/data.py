"""FASE 1 - Pipeline de datos (ingeniería de datos).

Flujo completo:
  1. descargar_crudo()   Baja el corpus MARC (reseñas de Amazon) en español.
  2. preparar_datos()    Limpia, quita duplicados/fugas, agrupa estrellas en 3 clases
                         y guarda Parquet (train / validation / test).
  3. crear_dataset()     Lee el Parquet en STREAMING (por lotes pequeños, sin cargar
                         todo a memoria) y entrega un tf.data.Dataset con batches.
  4. pesos_de_clase()    Pesos para compensar que la clase neutral es minoritaria.

Clases:  0 = negativo (1-2 estrellas) | 1 = neutral (3) | 2 = positivo (4-5)
"""
import os
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

REPO_HF = "mteb/amazon_reviews_multi"     # espejo en Hugging Face (ver README)
NOMBRES_CLASES = ["negativo", "neutral", "positivo"]
SPLITS = ("train", "validation", "test")


# ---------------------------------------------------------------- 1. DESCARGA
def descargar_crudo(rutas: dict) -> dict:
    """Descarga los 3 archivos JSONL del español y los guarda en datos/crudo/.
    Si ya existen, no vuelve a descargar (así todo el equipo reutiliza Drive)."""
    carpeta = os.path.join(rutas["datos"], "crudo")
    os.makedirs(carpeta, exist_ok=True)
    salida = {}
    for split in SPLITS:
        destino = os.path.join(carpeta, f"es_{split}.jsonl")
        if not os.path.exists(destino):
            from huggingface_hub import hf_hub_download
            try:
                origen = hf_hub_download(repo_id=REPO_HF, repo_type="dataset",
                                         filename=f"es/{split}.jsonl")
            except Exception as e:
                raise RuntimeError(
                    f"No se pudo descargar es/{split}.jsonl de {REPO_HF}. "
                    "Puede que el espejo haya cambiado o ya no esté disponible. "
                    "Usa el corpus de respaldo (ver README) o sube los archivos a "
                    f"{carpeta} con los nombres es_train.jsonl, es_validation.jsonl, "
                    "es_test.jsonl.") from e
            shutil.copy2(origen, destino)
        salida[split] = destino
    return salida


# --------------------------------------------------------------- 2. PREPARAR
def estrellas_a_clase(estrellas: pd.Series) -> pd.Series:
    """1-2 -> 0 (negativo) | 3 -> 1 (neutral) | 4-5 -> 2 (positivo)."""
    return pd.Series(np.select([estrellas <= 2, estrellas == 3], [0, 1], default=2),
                     index=estrellas.index)


def _texto_y_estrellas(df: pd.DataFrame) -> pd.DataFrame:
    """Adapta el formato del archivo (los nombres de columnas pueden variar)."""
    if "review_body" in df.columns:                      # formato original de MARC
        titulo = df["review_title"].fillna("").astype(str) if "review_title" in df.columns else ""
        texto = (titulo + ". " + df["review_body"].fillna("").astype(str)).str.lstrip(". ")
    elif "text" in df.columns:                           # formato del espejo de MTEB
        texto = df["text"].fillna("").astype(str)
    else:
        raise ValueError(f"No encuentro la columna de texto. Columnas: {list(df.columns)}")

    col = "stars" if "stars" in df.columns else "label" if "label" in df.columns else None
    if col is None:
        raise ValueError(f"No encuentro la columna de estrellas. Columnas: {list(df.columns)}")
    estrellas = pd.to_numeric(df[col], errors="coerce")
    if estrellas.min() == 0:                             # etiquetas 0-4 -> 1-5
        estrellas = estrellas + 1
    return pd.DataFrame({"texto": texto.str.strip(), "estrellas": estrellas})


def preparar_datos(rutas: dict, muestra_train: int = None, seed: int = 42,
                   forzar: bool = False) -> dict:
    """Devuelve un dict con las rutas de los Parquet:
       {'train','validation','test'} y, si muestra_train, 'train_muestra'."""
    carpeta = os.path.join(rutas["datos"], "procesado")
    os.makedirs(carpeta, exist_ok=True)
    salida = {s: os.path.join(carpeta, f"{s}.parquet") for s in SPLITS}
    if muestra_train:
        salida["train_muestra"] = os.path.join(carpeta, f"train_muestra_{muestra_train}.parquet")

    if not forzar and all(os.path.exists(p) for p in salida.values()):
        print("Los datos procesados ya existen; se reutilizan.")
        return salida

    crudo = descargar_crudo(rutas)
    dfs, bitacora = {}, {}
    for s in SPLITS:
        df = _texto_y_estrellas(pd.read_json(crudo[s], lines=True))
        n_ini = len(df)
        df = df.dropna(subset=["estrellas"])
        df = df[df["texto"].str.len() > 0]
        df = df.drop_duplicates(subset="texto")          # reseñas repetidas
        dfs[s] = df
        bitacora[s] = {"filas_crudas": n_ini, "tras_limpieza": len(df)}

    # Fuga de información: ningún texto de validation/test puede estar en train
    textos_train = set(dfs["train"]["texto"])
    for s in ("validation", "test"):
        antes = len(dfs[s])
        dfs[s] = dfs[s][~dfs[s]["texto"].isin(textos_train)]
        bitacora[s]["eliminadas_por_fuga"] = antes - len(dfs[s])

    resumen = {}
    for s in SPLITS:
        df = dfs[s].copy()
        df["clase"] = estrellas_a_clase(df["estrellas"]).astype("int32")
        df["estrellas"] = df["estrellas"].astype("int32")
        # Mezclamos UNA vez al escribir, para que la lectura en streaming
        # (en orden de archivo) ya traiga las clases revueltas.
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        df[["texto", "clase", "estrellas"]].to_parquet(salida[s], index=False)
        conteo = df["clase"].value_counts().sort_index()
        resumen[s] = {
            **bitacora[s],
            "filas_finales": len(df),
            "clases": {NOMBRES_CLASES[i]: int(conteo.get(i, 0)) for i in range(3)},
            "proporcion": {NOMBRES_CLASES[i]: round(float(conteo.get(i, 0)) / len(df), 4)
                           for i in range(3)},
            "palabras_promedio": round(float(df["texto"].str.split().str.len().mean()), 1),
        }
        if s == "train" and muestra_train:
            n = min(muestra_train, len(df))
            df.sample(n=n, random_state=seed)[["texto", "clase", "estrellas"]] \
              .to_parquet(salida["train_muestra"], index=False)
            resumen["train_muestra_filas"] = n

    with open(os.path.join(carpeta, "resumen_datos.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print("Datos procesados en:", carpeta)
    return salida


# --------------------------------------------------------------- 3. tf.data
def _generador(ruta, filas_por_lote=4096):
    """Lee el Parquet por trozos (streaming): nunca carga todo el archivo."""
    if isinstance(ruta, bytes):
        ruta = ruta.decode("utf-8")
    archivo = pq.ParquetFile(ruta)
    for lote in archivo.iter_batches(batch_size=filas_por_lote, columns=["texto", "clase"]):
        for texto, clase in zip(lote.column("texto").to_pylist(),
                                lote.column("clase").to_pylist()):
            yield texto, clase


def crear_dataset(ruta_parquet: str, batch_size: int = 64, shuffle: bool = False,
                  seed: int = 42, buffer_shuffle: int = 10_000) -> tf.data.Dataset:
    """Pipeline tf.data: lectura en streaming -> (mezcla) -> batches -> prefetch.
    Entrega pares (texto, clase) con texto de tipo string y clase entera."""
    ds = tf.data.Dataset.from_generator(
        _generador,
        args=(ruta_parquet,),
        output_signature=(tf.TensorSpec(shape=(), dtype=tf.string),
                          tf.TensorSpec(shape=(), dtype=tf.int32)))
    if shuffle:
        ds = ds.shuffle(buffer_shuffle, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    # Le decimos a Keras cuántos lotes hay (el número de filas sale de los
    # metadatos del Parquet, sin leer los datos). Así muestra el progreso y no
    # se confunde al terminar cada época.
    filas = pq.ParquetFile(ruta_parquet).metadata.num_rows
    ds = ds.apply(tf.data.experimental.assert_cardinality(-(-filas // batch_size)))
    return ds.prefetch(tf.data.AUTOTUNE)


# ------------------------------------------- 3b. tf.data TOKENIZADO (BETO)
def crear_dataset_tokenizado(ruta_parquet: str, tokenizer, batch_size: int = 32,
                             max_len: int = 128, shuffle: bool = False,
                             seed: int = 42, buffer_shuffle: int = 10_000,
                             filas_por_lote: int = 2048) -> tf.data.Dataset:
    """Igual que crear_dataset, pero tokeniza con el tokenizador de BETO.
    Cada trozo del Parquet se tokeniza en bloque (rápido) y se entrega por filas.
    Entrega ({'input_ids', 'attention_mask'}, clase), todo de longitud fija max_len
    (se corta lo que sobra y se rellena lo que falta)."""
    def gen():
        archivo = pq.ParquetFile(ruta_parquet)
        for lote in archivo.iter_batches(batch_size=filas_por_lote,
                                         columns=["texto", "clase"]):
            textos = lote.column("texto").to_pylist()
            clases = np.asarray(lote.column("clase").to_pylist(), dtype=np.int32)
            enc = tokenizer(textos, max_length=max_len, truncation=True,
                            padding="max_length", return_attention_mask=True,
                            return_token_type_ids=False, return_tensors="np")
            ids = enc["input_ids"].astype(np.int32)
            mascara = enc["attention_mask"].astype(np.int32)
            for i in range(len(textos)):
                yield {"input_ids": ids[i], "attention_mask": mascara[i]}, clases[i]

    firma = ({"input_ids": tf.TensorSpec(shape=(max_len,), dtype=tf.int32),
              "attention_mask": tf.TensorSpec(shape=(max_len,), dtype=tf.int32)},
             tf.TensorSpec(shape=(), dtype=tf.int32))
    ds = tf.data.Dataset.from_generator(gen, output_signature=firma)
    if shuffle:
        ds = ds.shuffle(buffer_shuffle, seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    filas = pq.ParquetFile(ruta_parquet).metadata.num_rows
    ds = ds.apply(tf.data.experimental.assert_cardinality(-(-filas // batch_size)))
    return ds.prefetch(tf.data.AUTOTUNE)


# ------------------------------------------------------- 4. PESOS DE CLASE
def pesos_de_clase(ruta_parquet: str) -> dict:
    """w_c = N / (K * n_c): las clases con menos ejemplos pesan más en la pérdida."""
    clases = pd.read_parquet(ruta_parquet, columns=["clase"])["clase"].to_numpy()
    w = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=clases)
    return {i: float(v) for i, v in enumerate(w)}
