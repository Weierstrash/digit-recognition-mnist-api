import os
import tensorflow as tf

from ml.model import build_model

ARTIFACT_PATH = "saved_model/model.keras"

#using the mean and std to 0 center the data
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

def preprocess(x, y):
    # x: uint8 [0..255] shape (28,28)
    x = tf.cast(x, tf.float32) / 255.0
    x = (x - MNIST_MEAN) / MNIST_STD
    x = tf.expand_dims(x, axis=-1)  # (28,28,1)
    return x, y

def main():
    os.makedirs(os.path.dirname(ARTIFACT_PATH), exist_ok=True)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE) #runnng preprocessing in paralell
        .shuffle(10_000)
        .batch(128)
        .prefetch(tf.data.AUTOTUNE)
    )

    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(128)
        .prefetch(tf.data.AUTOTUNE)
    )

    model = build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    model.fit(train_ds, validation_data=test_ds, epochs=5)

    model.save(ARTIFACT_PATH)  # Keras SavedModel-like format (.keras)
    print(f"Saved model to: {ARTIFACT_PATH}")

if __name__ == "__main__":
    main()

