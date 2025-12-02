import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.utils import to_categorical

def build_fashion_model():
    """
    Builds a custom CNN model for the Fashion-MNIST dataset.
    The architecture contains 3 convolutional blocks (Conv2D + BatchNorm + MaxPooling),
    followed by a fully connected classifier.
    """
    model = models.Sequential([

        # --- Block 1 ---
        layers.Conv2D(32, (3, 3), activation="relu", padding="same",
                      input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # --- Block 2 ---
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # --- Block 3 ---
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Flatten + Fully connected layers
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),  # helps reduce overfitting
        layers.Dense(10, activation="softmax")   # 10 Fashion-MNIST classes
    ])

    # Compile model with Adam optimizer
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def main():
    # 1. Load Fashion-MNIST dataset (already built into Keras)
    (x_train, y_train), (x_test, y_test) = fashion_mnist.load_data()

    # 2. Normalize pixel values (0–255 -> 0–1)
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Add channel dimension: (28,28) -> (28,28,1)
    x_train = x_train[..., tf.newaxis]
    x_test = x_test[..., tf.newaxis]

    # Convert labels to one-hot encoding
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    # 3. Build the model
    model = build_fashion_model()
    model.summary()  # print architecture

    # 4. Train the model
    history = model.fit(
        x_train, y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1  # reserve 10% of training data as validation
    )

    # 5. Evaluate on test set
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"\nTest accuracy: {test_acc:.4f}, test loss: {test_loss:.4f}")

    # 6. Save trained model
    model.save("fashion_cnn_model.h5")


if __name__ == "__main__":
    main()
