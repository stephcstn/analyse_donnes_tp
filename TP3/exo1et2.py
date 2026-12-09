"""
TP3 - Analyse de données : Auto-encodeurs avec Keras sur Fashion-MNIST
"""

import keras
from keras import layers
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mean_squared_error as mse

# ==============================================================================
# 1. CHARGEMENT ET PRÉTRAITEMENT DES DONNÉES FASHION-MNIST
# ==============================================================================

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


# ==============================================================================
# 2. AUTO-ENCODEUR AVEC UNE SEULE COUCHE CACHÉE
# ==============================================================================

# --- 2.1 Définition des modèles (Autoencodeur, Encodeur, Décodeur) ---

# Taille du code dans l'espace latent (compression de 784 pixels vers 32 valeurs)
taille_code = 32

# Images d'entrée (vecteurs de 784 pixels)
input_img = keras.Input(shape=(784,))

# Encodeur : couche cachée de 32 neurones avec activation ReLU
encoded = layers.Dense(taille_code, activation='relu')(input_img)

# Décodeur : couche de sortie de 784 neurones avec activation Sigmoïde
decoded = layers.Dense(784, activation='sigmoid')(encoded)

# Modèle complet pour l'autoencodeur
autoencoder = keras.Model(input_img, decoded)

# Modèle d'encodeur sur les données d'entrée pour obtenir le code
encoder = keras.Model(input_img, encoded)

# Entrée du décodeur : code dans l'espace latent
encoded_input = keras.Input(shape=(taille_code,))

# Récupérer la dernière couche de l'autoencodeur
decoder_layer = autoencoder.layers[-1]

# Modèle du décodeur
decoder = keras.Model(encoded_input, decoder_layer(encoded_input))

# Visualisation de l'architecture et du nombre de paramètres
autoencoder.summary()


# --- 2.2 Apprentissage et évaluation de la performance du modèle ---

# Compilation et entraînement du modèle sur 20 époques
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
plt.title('Losses - Autoencodeur 1 couche')
plt.legend()
plt.savefig('fig1_loss_simple.png')


# --- 2.3 Analyse des résultats de l'autoencodage avec le modèle appris ---

# 1. Encodage puis décodage des images de test
encoded_imgs = encoder.predict(x_test)
decoded_imgs = decoder.predict(encoded_imgs)

# 2. Visualisation des codes dans l'espace latent (vérification de la parcimonie)
n = 5
plt.figure(figsize=(20, 2))
for i in range(n):
    ax = plt.subplot(1, n, i + 1)
    # Affichage du vecteur de 32 valeurs sous forme de grille 8x4
    plt.imshow(encoded_imgs[i].reshape(8, 4), cmap='gray')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.suptitle("Représentation dans l'espace latent (32 coefficients)")
plt.savefig('fig2_espace_latent.png')

print(f"Proportion de zéros dans l'espace latent : {np.mean(encoded_imgs == 0):.2%}")

# 3. Visualisation des images originales vs images décodées
plt.figure(figsize=(20, 4))
for i in range(n):
    # Images originales
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Images décodées
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.savefig('fig3_reconstruction_simple.png')

# 4. Calcul des métriques MSE et SSIM sur tout l'ensemble de test
mse_scores = []
ssim_scores = []

for i in range(len(x_test)):
    img_orig = x_test[i].reshape(28, 28)
    img_dec = decoded_imgs[i].reshape(28, 28)
    
    mse_scores.append(mse(img_orig, img_dec))
    ssim_scores.append(ssim(img_orig, img_dec, data_range=1.0))

print(f"MSE moyen  : {np.mean(mse_scores):.4f}")
print(f"SSIM moyen : {np.mean(ssim_scores):.4f}")

# 5. Analyse par boîtes à moustaches (Boxplots)
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.boxplot(mse_scores)
plt.title('Distribution du MSE (1 couche)')

plt.subplot(1, 2, 2)
plt.boxplot(ssim_scores)
plt.title('Distribution du SSIM (1 couche)')

plt.savefig('fig4_boxplots_simple.png')


# --- 2.4 Paramétrage (Influence de la taille du code et des époques) ---

tailles_code = [8, 16, 32, 64]
nepochs = 30

resultats_mse = {}
resultats_ssim = {}

plt.figure(figsize=(12, 5))

for tc in tailles_code:
    # Construction du modèle pour la taille de code testée
    input_img = keras.Input(shape=(784,))
    encoded = layers.Dense(tc, activation='relu')(input_img)
    decoded = layers.Dense(784, activation='sigmoid')(encoded)
    ae = keras.Model(input_img, decoded)
    
    ae.compile(optimizer='adam', loss='binary_crossentropy')
    hist = ae.fit(
        x_train, x_train,
        epochs=nepochs,
        batch_size=256,
        shuffle=True,
        validation_data=(x_test, x_test),
        verbose=0
    )
    
    # Courbes de validation loss
    plt.plot(range(nepochs), hist.history['val_loss'], label=f'Val loss (code={tc})')
    
    # Prédiction et calcul des métriques
    dec_imgs = ae.predict(x_test, verbose=0)
    resultats_mse[tc] = [mse(x_test[i], dec_imgs[i]) for i in range(len(x_test))]
    resultats_ssim[tc] = [ssim(x_test[i].reshape(28, 28), dec_imgs[i].reshape(28, 28), data_range=1.0) for i in range(len(x_test))]

plt.title("Influence de la taille du code et des époques sur la Validation Loss")
plt.xlabel("Époques")
plt.ylabel("Validation Loss")
plt.legend()
plt.savefig('fig5_parametrage_loss.png')

# Comparaison des SSIM par boîtes à moustaches selon la taille du code
plt.figure(figsize=(8, 5))
plt.boxplot([resultats_ssim[tc] for tc in tailles_code], labels=[f"Code={tc}" for tc in tailles_code])
plt.title("Distribution du SSIM selon la taille de l'espace latent")
plt.ylabel("SSIM")
plt.savefig('fig6_parametrage_ssim.png')


# ==============================================================================
# 3. AUTO-ENCODEUR PROFOND (5 COUCHES CACHÉES)
# ==============================================================================

# --- 3.1 Définition du modèle ---

# Entrée : vecteur de 784 pixels
input_img = keras.Input(shape=(784,))

# Encodeur (couches cachées avec activation 'relu')
encoded = layers.Dense(128, activation='relu')(input_img)
encoded = layers.Dense(64, activation='relu')(encoded)
encoded = layers.Dense(32, activation='relu')(encoded)  # Espace latent

# Décodeur (couches cachées 'relu', sortie 'sigmoid')
decoded = layers.Dense(64, activation='relu')(encoded)
decoded = layers.Dense(128, activation='relu')(decoded)
decoded = layers.Dense(784, activation='sigmoid')(decoded)

# Configuration et résumé de l'autoencodeur profond
autoencoder = keras.Model(input_img, decoded)
autoencoder.summary()


# --- 3.2 Apprentissage ---

# Compilation et entraînement sur 50 époques
autoencoder.compile(optimizer='adam', loss='binary_crossentropy')

nepochs = 50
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
plt.title('Losses - Autoencodeur profond')
plt.legend()
plt.savefig('fig7_loss_profond.png')


# --- 3.3 Analyse des résultats de l'autoencodage avec le modèle appris ---

# Prédiction sur les images de test
decoded_imgs = autoencoder.predict(x_test)

# 1. Visualisation comparative (Originales vs Décodées)
n = 5
plt.figure(figsize=(20, 4))
for i in range(n):
    # Images originales
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Images décodées
    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
plt.savefig('fig8_reconstruction_profond.png')

# 2. Calcul des métriques MSE et SSIM
mse_scores = []
ssim_scores = []

for i in range(len(x_test)):
    img_orig = x_test[i].reshape(28, 28)
    img_dec = decoded_imgs[i].reshape(28, 28)
    
    mse_scores.append(mse(img_orig, img_dec))
    ssim_scores.append(ssim(img_orig, img_dec, data_range=1.0))

print(f"MSE moyen  : {np.mean(mse_scores):.4f}")
print(f"SSIM moyen : {np.mean(ssim_scores):.4f}")

# 3. Boîtes à moustaches (Boxplots)
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.boxplot(mse_scores)
plt.title('Distribution du MSE (Profond)')

plt.subplot(1, 2, 2)
plt.boxplot(ssim_scores)
plt.title('Distribution du SSIM (Profond)')

plt.savefig('fig9_boxplots_profond.png')


# ==============================================================================
# AFFICHAGE DE TOUTES LES FIGURES EN UNE SEULE FOIS
# ==============================================================================
plt.show()