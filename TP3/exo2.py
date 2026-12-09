import keras
from keras import layers

# Taille du code dans l'espace latent (compression de 784 pixels vers 32 valeurs)
taille_code = 32

# Images d'entrée (vecteurs de 784 pixels)
input_img = keras.Input(shape=(784,))

# Encodeur : couche cachée de 32 neurones avec activation ReLU
encoded = layers.Dense(taille_code, activation='relu')(input_img)

# Décodeur : couche de sortie de 784 neurones avec activation Sigmoïde
decoded = layers.Dense(784, activation='sigmoid')(encoded)