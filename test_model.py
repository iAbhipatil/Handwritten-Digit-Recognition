import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

# Load trained model
model = tf.keras.models.load_model("digit_model.keras")

# Load test data
(_, _), (x_test, y_test) = mnist.load_data()
x_test = x_test / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Random sample
idx = np.random.randint(0, len(x_test))
image = x_test[idx]

# Predict
prediction = model.predict(image.reshape(1,28,28,1))
digit = np.argmax(prediction)

# Display
plt.imshow(image.reshape(28,28), cmap="gray")
plt.title(f"Predicted Digit: {digit}")
plt.axis("off")
plt.show()
