"""Arquitecturas candidatas v3 preregistradas en la Enmienda 20.

El modulo construye los modelos de inferencia y los envoltorios de
entrenamiento (ruido del DAE, muestreo del VAE y control denso de 60 celdas).
El entrenamiento, el early stopping y la calibracion de tau se implementan en
`fase1_v3_train.py`; el spike TFLM usa los constructores de inferencia.
"""
from __future__ import annotations

from typing import Any

import numpy as np

FEATURE_DIM = 12
SEQ_LEN = 5
SEEDS = (42, 43, 44)
CANDIDATES = ("dae", "vae", "conv1d", "gru")

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "dae": {
        "input_shape": (FEATURE_DIM,),
        "output_shapes": ((FEATURE_DIM,),),
        "training_input": "12 features estandarizadas; ruido gaussiano sigma=0.05",
        "score": "MSE de reconstruccion sobre entrada limpia",
    },
    "vae": {
        "input_shape": (FEATURE_DIM,),
        "output_shapes": ((FEATURE_DIM,), (8,), (8,)),
        "training_input": "12 features estandarizadas; muestreo reparametrizado",
        "score": "ELBO negativo con z=mu (primario); MSE de reconstruccion (sensibilidad)",
    },
    "conv1d": {
        "input_shape": (SEQ_LEN, FEATURE_DIM),
        "output_shapes": ((SEQ_LEN, FEATURE_DIM),),
        "training_input": "secuencia 5x12 de subventanas de 10 mensajes",
        "score": "MSE de reconstruccion medio sobre 5x12",
    },
    "gru": {
        "input_shape": (SEQ_LEN, FEATURE_DIM),
        "output_shapes": ((SEQ_LEN, FEATURE_DIM),),
        "training_input": "secuencia 5x12 de subventanas de 10 mensajes",
        "score": "MSE de reconstruccion medio sobre 5x12",
        "note": "referencia PC; solo desplegable si conversion INT8 y ops TFLM lo permiten",
    },
}


def _keras_layers_model():
    import keras

    return keras


def build_dae(input_shape: tuple[int, ...] = (FEATURE_DIM,)):
    """AE denoising denso 12->32->16->8->16->32->12 (salida lineal)."""
    keras = _keras_layers_model()
    dim = input_shape[0]
    inp = keras.Input(shape=input_shape, name="input")
    x = keras.layers.Dense(32, activation="relu", name="enc1")(inp)
    x = keras.layers.Dense(16, activation="relu", name="enc2")(x)
    x = keras.layers.Dense(8, activation="relu", name="bottleneck")(x)
    x = keras.layers.Dense(16, activation="relu", name="dec1")(x)
    x = keras.layers.Dense(32, activation="relu", name="dec2")(x)
    out = keras.layers.Dense(dim, activation="linear", name="recon")(x)
    return keras.Model(inp, out, name="ae_mqtt_dae")


def build_vae_inference(input_shape: tuple[int, ...] = (FEATURE_DIM,),
                        latent_dim: int = 8):
    """VAE de inferencia: decoder usa z=mu y devuelve [recon, mu, logvar]."""
    keras = _keras_layers_model()
    dim = input_shape[0]
    inp = keras.Input(shape=input_shape, name="input")
    x = keras.layers.Dense(32, activation="relu", name="enc1")(inp)
    x = keras.layers.Dense(16, activation="relu", name="enc2")(x)
    mu = keras.layers.Dense(latent_dim, name="mu")(x)
    logvar = keras.layers.Dense(latent_dim, name="logvar")(x)
    h = keras.layers.Dense(16, activation="relu", name="dec1")(mu)
    h = keras.layers.Dense(32, activation="relu", name="dec2")(h)
    recon = keras.layers.Dense(dim, activation="linear", name="recon")(h)
    return keras.Model(inp, [recon, mu, logvar], name="ae_mqtt_vae_inference")


def build_conv1d_ae(input_shape: tuple[int, int] = (SEQ_LEN, FEATURE_DIM),
                    batch_size: int | None = None):
    """AE de convoluciones 1D sobre la secuencia 5x12.

    `batch_size=1` construye la variante de inferencia con lote fijo; es
    necesaria para que TFLite genere un grafo CONV_2D/RESHAPE sin ops
    dinamicas que TFLM no soporta. El modelo de entrenamiento usa lote
    dinamico (`batch_size=None`) y comparte arquitectura y pesos.
    """
    keras = _keras_layers_model()
    steps, channels = input_shape
    inp = (keras.Input(batch_shape=(batch_size, steps, channels), name="input")
           if batch_size is not None
           else keras.Input(shape=input_shape, name="input"))
    x = keras.layers.Conv1D(32, 3, padding="same", activation="relu")(inp)
    x = keras.layers.Conv1D(16, 3, padding="same", activation="relu")(x)
    x = keras.layers.Dense(8, activation="relu")(x)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Conv1D(32, 3, padding="same", activation="relu")(x)
    out = keras.layers.Conv1D(channels, 3, padding="same",
                              activation="linear", name="recon")(x)
    assert steps == SEQ_LEN
    return keras.Model(inp, out, name="ae_mqtt_conv1d")


def build_gru_ae(input_shape: tuple[int, int] = (SEQ_LEN, FEATURE_DIM)):
    """AE GRU sobre la secuencia 5x12 (referencia PC, no TinyML por defecto)."""
    keras = _keras_layers_model()
    steps, channels = input_shape
    inp = keras.Input(shape=input_shape, name="input")
    x = keras.layers.GRU(32, return_sequences=False)(inp)
    x = keras.layers.RepeatVector(steps)(x)
    x = keras.layers.GRU(32, return_sequences=True)(x)
    out = keras.layers.Dense(channels, activation="linear", name="recon")(x)
    return keras.Model(inp, out, name="ae_mqtt_gru")


def build_dae_training(input_shape: tuple[int, ...] = (FEATURE_DIM,),
                       noise_sigma: float = 0.05):
    """DAE de entrenamiento: GaussianNoise(0.05) antes del encoder denso.

    Tiene exactamente las mismas capas con pesos que `build_dae` en el mismo
    orden; la capa de ruido no tiene pesos y solo se activa en entrenamiento.
    """
    keras = _keras_layers_model()
    dim = input_shape[0]
    inp = keras.Input(shape=input_shape, name="input")
    x = keras.layers.GaussianNoise(noise_sigma, name="gaussian_noise")(inp)
    x = keras.layers.Dense(32, activation="relu", name="enc1")(x)
    x = keras.layers.Dense(16, activation="relu", name="enc2")(x)
    x = keras.layers.Dense(8, activation="relu", name="bottleneck")(x)
    x = keras.layers.Dense(16, activation="relu", name="dec1")(x)
    x = keras.layers.Dense(32, activation="relu", name="dec2")(x)
    out = keras.layers.Dense(dim, activation="linear", name="recon")(x)
    return keras.Model(inp, out, name="ae_mqtt_dae_train")


def _vae_sampling_layer():
    keras = _keras_layers_model()

    class VAESampling(keras.layers.Layer):
        """Reparametrizacion z = mu + exp(0.5*logvar)*eps.

        En entrenamiento muestrea eps ~ N(0,1); en inferencia usa z = mu,
        de modo que el modelo de entrenamiento coincide con
        `build_vae_inference` en su pasada determinista.
        """

        def call(self, inputs, training=None):
            mu, logvar = inputs
            if training:
                eps = keras.random.normal(
                    shape=keras.ops.shape(mu), dtype=mu.dtype)
                return mu + keras.ops.exp(0.5 * logvar) * eps
            return mu

    return VAESampling(name="vae_sampling")


def build_vae_training(input_shape: tuple[int, ...] = (FEATURE_DIM,),
                       latent_dim: int = 8):
    """VAE de entrenamiento con salida empaquetada [recon, mu, logvar].

    El orden de los pesos coincide con `build_vae_inference`: encoder,
    mu, logvar, decoder y reconstruccion. `vae_packed_loss` separa las tres
    componentes de la salida y aplica MSE + beta*KL.
    """
    keras = _keras_layers_model()
    dim = input_shape[0]
    inp = keras.Input(shape=input_shape, name="input")
    x = keras.layers.Dense(32, activation="relu", name="enc1")(inp)
    x = keras.layers.Dense(16, activation="relu", name="enc2")(x)
    mu = keras.layers.Dense(latent_dim, name="mu")(x)
    logvar = keras.layers.Dense(latent_dim, name="logvar")(x)
    z = _vae_sampling_layer()([mu, logvar])
    h = keras.layers.Dense(16, activation="relu", name="dec1")(z)
    h = keras.layers.Dense(32, activation="relu", name="dec2")(h)
    recon = keras.layers.Dense(dim, activation="linear", name="recon")(h)
    packed = keras.layers.Concatenate(name="vae_packed")(
        [recon, mu, logvar])
    return keras.Model(inp, packed, name="ae_mqtt_vae_train")


def build_flat60_ae(input_shape: tuple[int, ...] = (SEQ_LEN * FEATURE_DIM,)):
    """Control denso sobre las 60 celdas aplanadas de la secuencia 5x12."""
    keras = _keras_layers_model()
    dim = input_shape[0]
    inp = keras.Input(shape=input_shape, name="input")
    x = keras.layers.Dense(32, activation="relu")(inp)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dense(8, activation="relu")(x)
    x = keras.layers.Dense(16, activation="relu")(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    out = keras.layers.Dense(dim, activation="linear", name="recon")(x)
    return keras.Model(inp, out, name="ae_mqtt_flat60")


def copy_weights_by_name(source, target) -> None:
    """Copia pesos capa por capa por nombre (evita depender del orden del grafo).

    El VAE de entrenamiento y el de inferencia tienen los mismos nombres de
    capa (`enc1`, `enc2`, `mu`, `logvar`, `dec1`, `dec2`, `recon`), pero Keras
    puede ordenar los tensores de pesos de forma distinta al haber ramas y
    varias salidas. Por eso se copia por nombre y se valida cada forma.
    """
    src = {layer.name: layer for layer in source.layers
           if getattr(layer, "weights", None)}
    dst = {layer.name: layer for layer in target.layers
           if getattr(layer, "weights", None)}
    if set(src) != set(dst):
        raise ValueError(
            f"capas con pesos distintas: {sorted(set(src) ^ set(dst))}")
    for name, dst_layer in dst.items():
        dst_weights = dst_layer.get_weights()
        src_weights = src[name].get_weights()
        if len(dst_weights) != len(src_weights):
            raise ValueError(f"capa {name}: numero de pesos distinto")
        for a, b in zip(dst_weights, src_weights):
            if tuple(a.shape) != tuple(b.shape):
                raise ValueError(
                    f"capa {name}: forma {tuple(a.shape)} != {tuple(b.shape)}")
        dst_layer.set_weights(src_weights)


def build_candidate(name: str, batch_size: int | None = None):
    """Construye el modelo de inferencia de un candidato preregistrado."""
    if name == "conv1d":
        return build_conv1d_ae(CANDIDATE_SPECS[name]["input_shape"],
                               batch_size=batch_size)
    builders = {
        "dae": build_dae,
        "vae": build_vae_inference,
        "gru": build_gru_ae,
    }
    if name not in builders:
        raise ValueError(f"candidato desconocido: {name!r}")
    if batch_size is not None:
        raise ValueError("batch_size fijo solo esta definido para conv1d")
    return builders[name](CANDIDATE_SPECS[name]["input_shape"])


def tile_sequence(X: np.ndarray, steps: int = SEQ_LEN) -> np.ndarray:
    """Convierte (N,12) en (N,steps,12) por repeticion (solo spike TFLM)."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
        raise ValueError(f"se esperaba (N, {FEATURE_DIM}), llego {arr.shape}")
    return np.repeat(arr[:, None, :], steps, axis=1)
