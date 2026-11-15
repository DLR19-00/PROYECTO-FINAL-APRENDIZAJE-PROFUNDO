"""FASE 2 - BETO (BERT preentrenado en español) con Transfer Learning.

Arquitectura:
    input_ids + attention_mask -> BETO -> vector [CLS] -> BatchNorm -> Dropout
        -> Dense(256, ReLU) -> Dropout -> Dense(3, softmax)

Dos etapas (lo que pide la rúbrica):
  1) Feature Extraction : BETO CONGELADO, solo se entrena la cabeza (lr alto).
  2) Fine-Tuning gradual: se DESCONGELAN las últimas N capas de BETO, cada vez
                          más capas y con tasa de aprendizaje α cada vez menor.

IMPORTANTE: transformers 5.x ya NO soporta TensorFlow. Hay que usar
transformers<5 y tf-keras (Keras 2), con TF_USE_LEGACY_KERAS=1 (ver notebook 02).
"""
import numpy as np
import tensorflow as tf

BETO_NOMBRE = "dccuchile/bert-base-spanish-wwm-cased"


# ------------------------------------------------------------------ carga
def cargar_tokenizador(nombre: str = BETO_NOMBRE):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(nombre)


def cargar_beto(nombre: str = BETO_NOMBRE):
    """Carga BETO en TensorFlow. Si el repositorio solo trae pesos de PyTorch,
    los convierte al vuelo (from_pt=True, requiere tener torch instalado)."""
    from transformers import TFAutoModel
    try:
        return TFAutoModel.from_pretrained(nombre)
    except Exception:
        return TFAutoModel.from_pretrained(nombre, from_pt=True)


# ------------------------------------------------------------- arquitectura
def construir_modelo_beto(bert, max_len: int = 128, unidades: int = 256,
                          dropout: float = 0.3, n_clases: int = 3):
    """Pone la cabeza de clasificación encima de BETO (ya cargado)."""
    ids = tf.keras.Input(shape=(max_len,), dtype=tf.int32, name="input_ids")
    mascara = tf.keras.Input(shape=(max_len,), dtype=tf.int32, name="attention_mask")
    ocultos = bert(input_ids=ids, attention_mask=mascara).last_hidden_state
    cls = ocultos[:, 0, :]                       # vector del token [CLS]: resume la reseña
    x = tf.keras.layers.BatchNormalization(name="bn_cabeza")(cls)
    x = tf.keras.layers.Dropout(dropout, name="dropout_1")(x)
    x = tf.keras.layers.Dense(unidades, activation="relu",
                              kernel_initializer="he_normal", name="oculta")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout_2")(x)
    salida = tf.keras.layers.Dense(n_clases, activation="softmax", name="salida")(x)
    return tf.keras.Model([ids, mascara], salida, name="beto_clasificador")


# --------------------------------------------------- congelar / descongelar
def congelar_todo(bert):
    """Etapa 1 (Feature Extraction): ningún peso de BETO cambia."""
    bert.trainable = False


def descongelar_ultimas(bert, n: int, incluir_embeddings: bool = False):
    """Etapa 2 (Fine-Tuning gradual): solo se entrenan las últimas n capas
    del encoder (BETO base tiene 12). Los embeddings y el pooler (que no usamos)
    se quedan congelados, salvo que incluir_embeddings=True."""
    bert.trainable = True
    principal = bert.bert
    principal.embeddings.trainable = incluir_embeddings
    if getattr(principal, "pooler", None) is not None:
        principal.pooler.trainable = False
    capas = principal.encoder.layer
    for i, capa in enumerate(capas):
        capa.trainable = i >= len(capas) - n


def compilar_beto(modelo, lr: float):
    """Hay que compilar de nuevo cada vez que cambia qué está congelado.
    clipnorm=1.0 recorta gradientes enormes (práctica estándar en BERT)."""
    modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])


def contar_parametros(modelo) -> dict:
    entrenables = int(sum(np.prod(w.shape) for w in modelo.trainable_weights))
    total = int(sum(np.prod(w.shape) for w in modelo.weights))
    return {"entrenables": entrenables, "total": total}
