"""BLOQUE 1 (Axel): datos + pipeline tf.data.
Contrato con los demás bloques:  from src.data import make_datasets
    train_ds, val_ds, test_ds, class_weights, meta = make_datasets()
    - cada batch: ({"input_ids": (B,128) int32, "attention_mask": (B,128) int32}, labels (B,) int32)
    - class_weights: dict {0: w0, 1: w1, 2: w2} listo para model.fit(class_weight=...)
"""
import numpy as np
import pandas as pd

from src import config
from src.utils import load_json, save_json

TEXT_CANDIDATES = ["review_body", "text", "sentence", "review"]
LABEL_CANDIDATES = ["stars", "label", "rating"]


# ----------------------------------------------------------------------------- carga
def load_raw_dataset():
    """Prueba cada dataset de config.DATASET_CANDIDATES. Devuelve (DatasetDict, nombre_usado)."""
    from datasets import load_dataset
    errors = []
    for name, cfg in config.DATASET_CANDIDATES:
        try:
            args = (name, cfg) if cfg else (name,)
            try:
                ds = load_dataset(*args, trust_remote_code=True)
            except TypeError:  # versiones de datasets sin trust_remote_code
                ds = load_dataset(*args)
            return ds, f"{name}:{cfg}"
        except Exception as e:  # noqa: BLE001 - queremos probar el siguiente mirror
            errors.append(f"{name}:{cfg} -> {type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError("Ningún dataset cargó:\n" + "\n".join(errors))


def _pick(columns, candidates, what):
    for c in candidates:
        if c in columns:
            return c
    raise KeyError(f"No encontré columna de {what}. Columnas disponibles: {list(columns)}. "
                   f"Pega esta salida para ajustar TEXT_CANDIDATES/LABEL_CANDIDATES.")


def to_dataframe(split) -> pd.DataFrame:
    """Normaliza un split de HF a DataFrame con columnas: text, stars (1..5), label (0..2)."""
    df = split.to_pandas() if hasattr(split, "to_pandas") else pd.DataFrame(split)
    tcol = _pick(df.columns, TEXT_CANDIDATES, "texto")
    lcol = _pick(df.columns, LABEL_CANDIDATES, "etiqueta/estrellas")
    out = pd.DataFrame({"text": df[tcol].astype(str), "raw": df[lcol].astype(int)})
    vals = set(out["raw"].unique())
    if vals <= {0, 1, 2, 3, 4} and 0 in vals:      # etiquetas 0-4  -> estrellas 1-5
        out["stars"] = out["raw"] + 1
    elif vals <= {1, 2, 3, 4, 5}:                   # ya son estrellas
        out["stars"] = out["raw"]
    else:
        raise ValueError(f"Etiquetas fuera de 0-4/1-5: {sorted(vals)}. Pega value_counts().")
    out["label"] = out["stars"].map(config.STARS_TO_CLASS).astype(int)
    out = out[out["text"].str.strip().str.len() > 0]          # elimina reseñas vacías
    return out.drop(columns="raw").reset_index(drop=True)


# ----------------------------------------------------------------------------- muestreo
def sample_per_star(df: pd.DataFrame, n_per_star: int, seed: int = config.SEED) -> pd.DataFrame:
    """Muestra n_per_star por estrella (estratificado por 1..5★ => proporciones 40/20/40 por clase)."""
    parts = [g.sample(n=min(n_per_star, len(g)), random_state=seed) for _, g in df.groupby("stars")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def build_splits(ds) -> dict:
    """Devuelve {'train','val','test'} como DataFrames normalizados y submuestreados."""
    keys = set(ds.keys())
    val_key = "validation" if "validation" in keys else ("dev" if "dev" in keys else None)
    train = to_dataframe(ds["train"])
    test = to_dataframe(ds["test"])
    if val_key:
        val = to_dataframe(ds[val_key])
    else:  # ASUMO: si no hay validación oficial, se aparta de train SIN solaparse con él
        val = sample_per_star(train, config.N_EVAL_PER_STAR)
        train = train.merge(val[["text"]].drop_duplicates(), on="text", how="left", indicator=True)
        train = train[train["_merge"] == "left_only"].drop(columns="_merge")
    return {
        "train": sample_per_star(train, config.N_TRAIN_PER_STAR),
        "val": sample_per_star(val, config.N_EVAL_PER_STAR),
        "test": sample_per_star(test, config.N_EVAL_PER_STAR),
    }


# ----------------------------------------------------------------------------- tokenización
def get_tokenizer():
    from transformers import AutoTokenizer
    # do_lower_case=False: BETO "cased" distingue mayúsculas; algunas configs del Hub lo omiten.
    return AutoTokenizer.from_pretrained(config.MODEL_NAME, do_lower_case=False)


def tokenize_texts(texts, tokenizer, chunk: int = 5000) -> dict:
    ids, masks = [], []
    texts = list(texts)
    for i in range(0, len(texts), chunk):
        enc = tokenizer(texts[i:i + chunk], max_length=config.MAX_LENGTH,
                        padding="max_length", truncation=True, return_tensors="np")
        ids.append(enc["input_ids"].astype(np.int32))
        masks.append(enc["attention_mask"].astype(np.int32))
    return {"input_ids": np.concatenate(ids), "attention_mask": np.concatenate(masks)}


def compute_class_weights(y: np.ndarray) -> dict:
    """w_k = m / (K * m_k)  (equivale a sklearn 'balanced')."""
    m, K = len(y), config.NUM_CLASSES
    counts = np.bincount(y, minlength=K)
    return {int(k): float(m / (K * counts[k])) for k in range(K)}


# ----------------------------------------------------------------------------- caché en Drive
def build_and_cache_arrays() -> dict:
    """Pasos 3-6: carga -> 3 clases -> submuestreo -> tokeniza -> guarda npz + pesos + reporte."""
    config.ensure_dirs()
    ds, used = load_raw_dataset()
    splits = build_splits(ds)
    tok = get_tokenizer()
    report = {"dataset_usado": used, "max_length": config.MAX_LENGTH, "seed": config.SEED,
              "tokenizer_vocab_size": int(tok.vocab_size), "pad_token_id": int(tok.pad_token_id)}
    for name, df in splits.items():
        arrs = tokenize_texts(df["text"], tok)
        np.savez_compressed(config.DATA_DIR / f"{name}.npz", labels=df["label"].to_numpy(np.int32), **arrs)
        df.to_csv(config.DATA_DIR / f"{name}_texts.csv", index=False)  # para análisis de errores / demo
        report[name] = {"n": int(len(df)),
                        "por_clase": {config.CLASS_NAMES[k]: int(v) for k, v in
                                      df["label"].value_counts().sort_index().items()},
                        "por_estrella": {int(k): int(v) for k, v in
                                         df["stars"].value_counts().sort_index().items()}}
    cw = compute_class_weights(splits["train"]["label"].to_numpy())
    save_json(cw, config.DATA_DIR / "class_weights.json")
    report["class_weights"] = cw
    save_json(report, config.DATA_DIR / "data_report.json")
    save_json(report, config.METRICS_DIR / "data_report.json")
    return report


# ----------------------------------------------------------------------------- tf.data
def make_tf_dataset(arrays: dict, batch_size: int = config.BATCH_SIZE, shuffle: bool = False):
    import tensorflow as tf
    feats = {"input_ids": arrays["input_ids"], "attention_mask": arrays["attention_mask"]}
    ds = tf.data.Dataset.from_tensor_slices((feats, arrays["labels"]))
    if shuffle:  # solo train; buffer = todo el dataset => mezcla uniforme
        ds = ds.shuffle(buffer_size=len(arrays["labels"]), seed=config.SEED,
                        reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_datasets(batch_size: int = config.BATCH_SIZE):
    """INTERFAZ PÚBLICA: lee los npz de Drive y devuelve los tf.data listos."""
    arrays = {n: dict(np.load(config.DATA_DIR / f"{n}.npz")) for n in ("train", "val", "test")}
    class_weights = {int(k): v for k, v in load_json(config.DATA_DIR / "class_weights.json").items()}
    meta = load_json(config.DATA_DIR / "data_report.json")
    return (make_tf_dataset(arrays["train"], batch_size, shuffle=True),
            make_tf_dataset(arrays["val"], batch_size),
            make_tf_dataset(arrays["test"], batch_size),
            class_weights, meta)
