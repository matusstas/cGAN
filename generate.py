"""Generate handwritten digits with the pretrained cGAN generator.

Examples:
    python generate.py --digit 7                      # 10 images of the digit 7
    python generate.py --digit 0 1 2 3 --count 8      # one row per digit
    python generate.py --count 10 --seed 42 --out grid.png   # all digits 0-9
"""
import argparse
import os
import warnings

# Hide TensorFlow's C++ start-up logs, this must be set before TensorFlow is imported
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt

LATENT_VECTOR_DIM = 100
N_CLASSES = 10


def parse_args():
    parser = argparse.ArgumentParser(description="Generate handwritten digits with the pretrained cGAN.")
    parser.add_argument("--digit", type=int, nargs="+", default=list(range(N_CLASSES)),
                        choices=range(N_CLASSES), metavar="0-9",
                        help="digit(s) to generate, one row per digit (default: all digits 0-9)")
    parser.add_argument("--count", type=int, default=10, help="number of images per digit (default: 10)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducible results")
    parser.add_argument("--scale", type=int, default=4, help="upscale factor of the saved image (default: 4)")
    parser.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cgan.h5"),
                        help="path to the generator model (default: cgan.h5 next to this script)")
    parser.add_argument("--out", default="generated.png", help="output image path (default: generated.png)")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be at least 1")
    if args.scale < 1:
        parser.error("--scale must be at least 1")
    return args


def build_generator():
    """Same architecture as build_generator() in cgan.ipynb."""
    from tensorflow.keras import Input, Model
    from tensorflow.keras.layers import Concatenate, Conv2D, Conv2DTranspose, Dense, Embedding, LeakyReLU, Reshape

    input_label = Input(shape=(1,))
    l = Embedding(N_CLASSES, 50)(input_label)
    l = Dense(7 * 7)(l)
    l = Reshape((7, 7, 1))(l)

    input_latent_vector = Input(shape=(LATENT_VECTOR_DIM,))
    lv = Dense(7 * 7 * 128)(input_latent_vector)
    lv = LeakyReLU(0.2)(lv)
    lv = Reshape((7, 7, 128))(lv)

    x = Concatenate()([lv, l])
    x = Conv2DTranspose(128, (4, 4), strides=(2, 2), padding="same")(x)
    x = LeakyReLU(0.2)(x)
    x = Conv2DTranspose(128, (4, 4), strides=(2, 2), padding="same")(x)
    x = LeakyReLU(0.2)(x)

    output = Conv2D(1, (8, 8), activation="sigmoid", padding="same")(x)
    return Model([input_latent_vector, input_label], output)


def load_generator(path):
    """Load the generator saved by the notebook.

    Keras 3 (TensorFlow 2.16 and newer) cannot rebuild this HDF5 model from its config,
    so in that case the architecture is rebuilt here and only the weights are loaded.
    """
    try:
        # Keras 3 prints deprecation warnings for the old config before it fails
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return tf.keras.models.load_model(path, compile=False)
    except (TypeError, ValueError):
        generator = build_generator()
        generator.load_weights(path)
        return generator


def generate(generator, digits, count, seed=None):
    """Return an array of shape (len(digits), count, height, width) with values in 0-1."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(digits, count).reshape(-1, 1)
    latent_vectors = rng.standard_normal((len(labels), LATENT_VECTOR_DIM)).astype(np.float32)
    images = generator.predict([latent_vectors, labels], batch_size=256, verbose=0)
    return images.reshape(len(digits), count, *images.shape[1:3])


def to_grid(images, scale):
    """Tile images of shape (rows, cols, h, w) into one (rows*h*scale, cols*w*scale) image."""
    rows, cols, h, w = images.shape
    grid = images.transpose(0, 2, 1, 3).reshape(rows * h, cols * w)
    return np.kron(grid, np.ones((scale, scale), dtype=grid.dtype))


def main():
    args = parse_args()
    generator = load_generator(args.model)
    images = generate(generator, args.digit, args.count, args.seed)
    plt.imsave(args.out, to_grid(images, args.scale), cmap="gray", vmin=0.0, vmax=1.0)
    print(f"Saved {images.shape[0] * images.shape[1]} images to {args.out}")


if __name__ == "__main__":
    main()
