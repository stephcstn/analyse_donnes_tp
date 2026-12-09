import keras
from keras import layers
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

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

# Taille du code dans l'espace latent (compression de 784 pixels vers 32 valeurs)
taille_code = 32

# Images d'entrée (vecteurs de 784 pixels)
input_img = keras.Input(shape=(784,))

# Encodeur : couche cachée de 32 neurones avec activation ReLU
encoded = layers.Dense(taille_code, activation='relu')(input_img)

# Décodeur : couche de sortie de 784 neurones avec activation Sigmoïde
decoded = layers.Dense(784, activation='sigmoid')(encoded)

#   exo2.1

# Modèle complet pour l'autoencodeur
autoencoder = keras.Model(input_img, decoded)

# Modèle d'encodeur sur les données d'entrée pour obtenir le code
encoder = keras.Model(input_img, encoded)

# Entrée du décodeur : code dans l'espace latent
encoded_input = keras.Input(shape=(taille_code,))

# Récupérer la dernière couche de l'autoencodeur (attention : -1 et non =1)
decoder_layer = autoencoder.layers[-1]

# Modèle du décodeur
decoder = keras.Model(encoded_input, decoder_layer(encoded_input))

# Visualisation de l'architecture et du nombre de paramètres
autoencoder.summary()

# Compilation et entraînement du modèle
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

nepochs = 20
autoencoder_train = autoencoder.fit(
    x_train, x_train,
    epochs=nepochs,
    batch_size=256,
    shuffle=True,
    validation_data=(x_test, x_test)
)

# Tracé des courbes de training loss et validation loss
loss = autoencoder_train.history['loss']
val_loss = autoencoder_train.history['val_loss']
epochs = range(nepochs)

plt.figure()
plt.plot(epochs, loss, 'bo', label='Training loss')
plt.plot(epochs, val_loss, 'b', label='Validation Loss')
plt.title('Losses')
plt.legend()
plt.show()