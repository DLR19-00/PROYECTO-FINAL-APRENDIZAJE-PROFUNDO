"""Modelos del proyecto.
 - build_beto_classifier(): BETO (TFBertModel) + cabeza propia Dropout/BatchNorm  -> Bloque 3 (Kevin)
 - set_encoder_trainable(): congelar / descongelar últimas N capas               -> Bloques 3 y 4
 - compile_fine_tuning()  : AdamW (LR 2e-5, weight_decay 0.01)                       -> Bloque 4 (Luis)
 - build_baseline_mlp()   : MLP denso (Embedding + promedio enmascarado)             -> Bloque 2 (Alondra)
"""
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")   # antes de importar TF

import numpy as np
import tensorflow as tf
from transformers import TFBertModel

from src import config

HEAD_LAYER_NAMES = ["head_dense", "head_bn", "head_out"]   # capas de la cabeza CON pesos


def build_beto_classifier(pooling: str = "cls", encoder_training=False, hidden_units: int = 256):
    """Devuelve (model, beto). `beto` es el TFBertModel compartido: congelar/descongelar se hace sobre él.

    pooling: "cls"  -> vector del token [CLS] (posición 0)
             "mean" -> promedio de los tokens reales (ignora padding con attention_mask)
    encoder_training: False -> el encoder corre SIEMPRE en modo inferencia (sin su dropout interno de 0.1);
                      usar False en Feature Extraction. None -> hereda el modo de fit()/predict()
                      (usar None en Fine-Tuning para que el dropout interno sí actúe).
    """
    beto = TFBertModel.from_pretrained(config.MODEL_NAME, from_pt=True)

    input_ids = tf.keras.Input(shape=(config.MAX_LENGTH,), dtype=tf.int32, name="input_ids")
    attention_mask = tf.keras.Input(shape=(config.MAX_LENGTH,), dtype=tf.int32, name="attention_mask")

    hidden = beto(input_ids=input_ids, attention_mask=attention_mask,
                  training=encoder_training).last_hidden_state              # (B, 128, 768)

    if pooling == "cls":
        pooled = tf.keras.layers.Lambda(lambda t: t[:, 0, :], name="pool_cls")(hidden)
    elif pooling == "mean":
        def _mean(args):
            h, m = args
            m = tf.cast(m, h.dtype)[:, :, None]
            return tf.reduce_sum(h * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)
        pooled = tf.keras.layers.Lambda(_mean, name="pool_mean")([hidden, attention_mask])
    else:
        raise ValueError("pooling debe ser 'cls' o 'mean'")

    # ---- Cabeza: Dropout + BatchNorm SOLO aquí (nunca dentro del encoder) ----
    x = tf.keras.layers.Dropout(config.DROPOUT_RATE, name="head_dropout_in")(pooled)
    x = tf.keras.layers.Dense(hidden_units, name="head_dense")(x)
    x = tf.keras.layers.BatchNormalization(name="head_bn")(x)
    x = tf.keras.layers.Activation("relu", name="head_relu")(x)
    x = tf.keras.layers.Dropout(config.DROPOUT_RATE, name="head_dropout_out")(x)
    outputs = tf.keras.layers.Dense(config.NUM_CLASSES, activation="softmax", name="head_out")(x)

    model = tf.keras.Model(inputs=[input_ids, attention_mask], outputs=outputs, name=f"beto_{pooling}")
    return model, beto


def set_encoder_trainable(beto, n_last: int = 0) -> None:
    """n_last=0 -> encoder 100% congelado (Feature Extraction).
    n_last=N -> solo las últimas N capas Transformer entrenables (Fine-Tuning).
    IMPORTANTE: después de llamar esto hay que RECOMPILAR el modelo."""
    main = beto.layers[0]                  # TFBertMainLayer: es un Layer (no tiene .layers)
    if n_last == 0:
        main.trainable = False
        return
    main.trainable = True                  # el padre debe ser True o Keras ignora a los hijos
    main.embeddings.trainable = False
    for layer in main.encoder.layer[:-n_last]:
        layer.trainable = False
    main.pooler.trainable = False          # la cabeza usa [CLS]/mean de last_hidden_state, no el pooler


def compile_feature_extraction(model, lr: float = config.LR_FEATURE_EXTRACTION):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy",   # y entero 0/1/2 + salida softmax
                  metrics=["accuracy"])


def save_head_weights(model, path) -> None:
    """Guarda SOLO los pesos de la cabeza (~0.8 MB): portátil y robusto para la exposición."""
    arrays = {}
    for name in HEAD_LAYER_NAMES:
        for i, w in enumerate(model.get_layer(name).get_weights()):
            arrays[f"{name}__{i}"] = w
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    np.savez(path, **arrays)


def load_head_weights(model, path) -> None:
    data = np.load(path)
    for name in HEAD_LAYER_NAMES:
        layer = model.get_layer(name)
        n = len(layer.get_weights())
        layer.set_weights([data[f"{name}__{i}"] for i in range(n)])


# ----------------------------------------------------------------------------- BASELINE (Bloque 2)
def build_baseline_mlp(vocab_size: int = 31002, embed_dim: int = 128,
                       hidden1: int = 256, hidden2: int = 128):
    """MLP denso: Embedding entrenable -> promedio enmascarado -> Dense ReLU x2 -> softmax.
    vocab_size=31002 es el tamaño real del tokenizador de BETO (verificado en el notebook 00)."""
    input_ids = tf.keras.Input(shape=(config.MAX_LENGTH,), dtype=tf.int32, name="input_ids")
    attention_mask = tf.keras.Input(shape=(config.MAX_LENGTH,), dtype=tf.int32, name="attention_mask")

    emb = tf.keras.layers.Embedding(vocab_size, embed_dim, name="embedding")(input_ids)   # (B,128,embed_dim)

    def _masked_mean(args):
        e, m = args
        m = tf.cast(m, e.dtype)[:, :, None]                                  # (B,128,1): 1 real, 0 relleno
        return tf.reduce_sum(e * m, axis=1) / tf.maximum(tf.reduce_sum(m, axis=1), 1.0)

    pooled = tf.keras.layers.Lambda(_masked_mean, name="masked_mean")([emb, attention_mask])

    x = tf.keras.layers.Dense(hidden1, activation="relu", kernel_initializer="he_normal",
                              name="mlp_dense_1")(pooled)
    x = tf.keras.layers.Dropout(config.DROPOUT_RATE, name="mlp_dropout")(x)
    x = tf.keras.layers.Dense(hidden2, activation="relu", kernel_initializer="he_normal",
                              name="mlp_dense_2")(x)
    outputs = tf.keras.layers.Dense(config.NUM_CLASSES, activation="softmax", name="mlp_out")(x)
    return tf.keras.Model(inputs=[input_ids, attention_mask], outputs=outputs, name="baseline_mlp")


def compile_baseline(model, lr: float = 1e-3):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


# ----------------------------------------------------------------------------- FINE-TUNING (Bloque 4)
def compile_fine_tuning(model, lr: float = config.LR_FINE_TUNING, weight_decay: float = config.WEIGHT_DECAY):
    """AdamW con LR pequeño. Llamar DESPUÉS de set_encoder_trainable (recompilar es obligatorio).
    El weight decay NO se aplica a sesgos ni a LayerNorm/BatchNorm (como en el AdamW original de BERT):
    encogerlos no regulariza, solo distorsiona la normalización."""
    opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay)
    if hasattr(opt, "exclude_from_weight_decay"):
        opt.exclude_from_weight_decay(var_names=["bias", "LayerNorm", "head_bn"])
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
