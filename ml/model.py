import tensorflow as tf

def build_model(num_classes: int = 10) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(28, 28, 1), name="image")
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)  # logits (no softmax)

    model = tf.keras.Model(inputs=inputs, outputs=logits, name="digit_cnn")
    return model
