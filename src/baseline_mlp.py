"""FASE 1 - Modelo baseline: Perceptrón Multicapa (MLP) denso en Keras.

Texto -> TextVectorization (TF-IDF, 20 000 palabras) -> Dense(ReLU) -> Dense(ReLU)
      -> Dense(3, softmax).  Pérdida: entropía cruzada categórica.

El vectorizador va DENTRO del modelo: el modelo recibe texto crudo.
Es un baseline "bolsa de palabras": ignora el orden de las palabras, y esa es
justo la limitación que BETO (Fase 2) debe superar.
"""
import tensorflow as tf


def estandarizar(texto):
    """Minúsculas, deja letras/números (con acentos y ñ) y colapsa espacios."""
    texto = tf.strings.lower(texto, encoding="utf-8")
    texto = tf.strings.regex_replace(texto, r"[^a-z0-9áéíóúüñ\s]", " ")
    return tf.strings.regex_replace(texto, r"\s+", " ")


def construir_mlp(train_ds, max_tokens=20000, capas=(256, 128), dropout=0.3,
                  lr=1e-3, n_clases=3):
    # 1) El vocabulario y los pesos IDF se aprenden SOLO con train (sin fuga)
    vectorizador = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens, standardize=estandarizar,
        output_mode="tf_idf", name="vectorizador")
    vectorizador.adapt(train_ds.map(lambda texto, clase: texto))

    # 2) Capas densas
    entrada = tf.keras.Input(shape=(), dtype=tf.string, name="texto")
    x = vectorizador(entrada)
    for i, unidades in enumerate(capas, start=1):
        x = tf.keras.layers.Dense(unidades, activation="relu",
                                  kernel_initializer="he_normal",
                                  name=f"oculta_{i}")(x)
        if dropout > 0:
            x = tf.keras.layers.Dropout(dropout, name=f"dropout_{i}")(x)
    salida = tf.keras.layers.Dense(n_clases, activation="softmax", name="salida")(x)

    modelo = tf.keras.Model(entrada, salida, name="mlp_baseline")
    modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    return modelo
