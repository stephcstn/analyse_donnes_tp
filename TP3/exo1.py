import numpy as np
import tensorflow as tf

# Chargement du jeu de données
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

# Vérification des dimensions
assert x_train.shape == (60000, 28, 28)
assert x_test.shape == (10000, 28, 28)
assert y_train.shape == (60000,)
assert y_test.shape == (10000,)

# Normalisation des pixels entre 0 et 1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Vectorisation des images 28x28 en vecteurs de 784 coefficients
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))

print("Forme de x_train :", x_train.shape)  # (60000, 784)
print("Forme de x_test  :", x_test.shape)   # (10000, 784)