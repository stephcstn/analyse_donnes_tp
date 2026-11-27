#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP2 - Analyse de données : L'analyse en composantes principales (ACP)
Partie 2 : Données réelles - Imagerie multispectrale (Indian Pines)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.decomposition import PCA

FIG_DIR = "figures_exo2"
os.makedirs(FIG_DIR, exist_ok=True)

# Noms des 16 classes de vérité terrain (0 = Arrière-plan / Non classé)
CLASS_NAMES = [
    "0: Background (Non classé)",
    "1: Alfalfa",
    "2: Corn-notill",
    "3: Corn-mintill",
    "4: Corn",
    "5: Grass-pasture",
    "6: Grass-trees",
    "7: Grass-pasture-mowed",
    "8: Hay-windrowed",
    "9: Oats",
    "10: Soybean-notill",
    "11: Soybean-mintill",
    "12: Soybean-clean",
    "13: Wheat",
    "14: Woods",
    "15: Buildings-Grass-Trees-Drives",
    "16: Stone-Steel-Towers",
]


def normalize_minmax(arr):
    """Normalise un tableau entre 0 et 1 (min-max)."""
    arr_min = np.min(arr)
    arr_max = np.max(arr)
    if arr_max == arr_min:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - arr_min) / (arr_max - arr_min)


def main():
    # =========================================================================
    # 1. Chargement des données et affichage initial
    # =========================================================================
    print("=" * 70)
    print("1. CHARGEMENT DES DONNÉES INDIAN PINES")
    print("=" * 70)

    imgtmp = loadmat("Indian_pines_corrected.mat")
    img = np.float32(imgtmp["indian_pines_corrected"])
    maptmp = loadmat("Indian_pines_gt.mat")
    gt_map = maptmp["indian_pines_gt"]

    h, w, n_bands = img.shape
    n_pixels = h * w
    print(f"Dimensions de l'image (img)      : {img.shape} (type: {img.dtype})")
    print(f"Plage des valeurs de réflectance : [{np.min(img):.1f}, {np.max(img):.1f}]")
    print(f"Dimensions vérité terrain (map)  : {gt_map.shape} (type: {gt_map.dtype})")
    print(f"Classes présentes dans map       : {np.unique(gt_map)}")

    # Affichage de la composante (bande) 18 et de la vérité terrain
    res = img[:, :, 18]
    res_norm = (res - np.min(res)) / (np.max(res) - np.min(res))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(res_norm, cmap="gray")
    axes[0].set_title("Extrait d'une bande spectrale (bande n°18 normalisée)")
    axes[0].set_xlabel("X (pixels)")
    axes[0].set_ylabel("Y (pixels)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(gt_map, cmap="nipy_spectral", interpolation="nearest")
    axes[1].set_title("Vérité terrain (Indian Pines - 16 classes + fond)")
    axes[1].set_xlabel("X (pixels)")
    axes[1].set_ylabel("Y (pixels)")
    cbar1 = plt.colorbar(im1, ax=axes[1], ticks=range(0, 17), fraction=0.046, pad=0.04)
    cbar1.set_label("Indice de classe")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "01_bande18_et_verite_terrain.png"), dpi=200)

    # =========================================================================
    # 2. Application de l'ACP sur l'image multispectrale
    # =========================================================================
    print("\n" + "=" * 70)
    print("2. APPLICATION DE L'ACP")
    print("=" * 70)

    # Mise sous forme d'un tableau (145*145) lignes x 200 colonnes
    X = np.reshape(img, (n_pixels, n_bands))
    print(f"Dimensions du tableau X avant ACP : {X.shape} ({n_pixels} individus x {n_bands} variables)")

    pca = PCA(n_components=n_bands)
    cc = pca.fit_transform(X)
    print(f"Dimensions des projections (cc)   : {cc.shape}")

    # =========================================================================
    # 3. Évaluation du nombre d'axes nécessaires (Inertie expliquée)
    # =========================================================================
    print("\n" + "=" * 70)
    print("3. ÉVALUATION DE L'INERTIE EXPLIQUÉE (VARIANCE)")
    print("=" * 70)

    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    print("Part de variance expliquée par les premiers axes :")
    for k in range(10):
        print(
            f"  Axe {k+1:2d} : valeur propre = {pca.explained_variance_[k]:11.2f} | "
            f"variance = {evr[k]*100:6.2f} % | cumulée = {cum_evr[k]*100:6.2f} %"
        )

    print("\nNombre d'axes requis selon le seuil d'information souhaité :")
    for seuil in [0.80, 0.90, 0.95, 0.98, 0.99, 0.995]:
        nb_axes = int(np.searchsorted(cum_evr, seuil) + 1)
        print(f"  >= {seuil*100:5.1f} % de variance expliquée : {nb_axes:2d} axe(s) ({cum_evr[nb_axes-1]*100:.2f} %)")

    # Tracé du scree-plot (inertie expliquée cumulée et par axe)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Vue globale sur les 200 composantes
    axes[0].plot(range(1, n_bands + 1), cum_evr * 100, "b-", linewidth=2, label="Variance cumulée (%)")
    axes[0].axhline(y=95, color="r", linestyle="--", label="Seuil 95 % (5 axes)")
    axes[0].axhline(y=99, color="g", linestyle="--", label="Seuil 99 % (25 axes)")
    axes[0].set_title("Évolution de l'inertie expliquée cumulée (200 axes)")
    axes[0].set_xlabel("Nombre d'axes factoriels")
    axes[0].set_ylabel("Inertie expliquée cumulée (%)")
    axes[0].set_xlim(1, n_bands)
    axes[0].set_ylim(60, 101)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(loc="lower right")

    # Zoom sur les 20 premiers axes
    n_zoom = 20
    x_zoom = np.arange(1, n_zoom + 1)
    axes[1].bar(x_zoom, evr[:n_zoom] * 100, alpha=0.6, color="steelblue", label="Variance par axe (%)")
    axes[1].plot(x_zoom, cum_evr[:n_zoom] * 100, "ro-", linewidth=2, markersize=5, label="Variance cumulée (%)")
    axes[1].axhline(y=90, color="orange", linestyle="--", label="Seuil 90 % (2 axes : 92.03 %)")
    axes[1].axhline(y=95, color="r", linestyle="--", label="Seuil 95 % (5 axes : 95.04 %)")
    axes[1].set_title("Scree-plot : zoom sur les 20 premiers axes factoriels")
    axes[1].set_xlabel("Indice de l'axe factoriel")
    axes[1].set_ylabel("Pourcentage de variance expliquée (%)")
    axes[1].set_xticks(x_zoom)
    axes[1].set_ylim(0, 102)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(loc="center right")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "02_scree_plot_inertie.png"), dpi=200)

    # =========================================================================
    # 4. Visualisation des projections (Niveaux de gris & Couleur RGB)
    # =========================================================================
    print("\n" + "=" * 70)
    print("4. VISUALISATION DES PROJECTIONS SUR LES AXES FACTORIELS")
    print("=" * 70)

    # 4.a Projection sur le principal axe factoriel (Axe 1) et les axes 2 et 3 en niveaux de gris
    pc1_img = normalize_minmax(np.reshape(cc[:, 0], (h, w)))
    pc2_img = normalize_minmax(np.reshape(cc[:, 1], (h, w)))
    pc3_img = normalize_minmax(np.reshape(cc[:, 2], (h, w)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for idx, (pc_im, title) in enumerate([
        (pc1_img, f"Axe principal 1 ({evr[0]*100:.2f} % d'inertie)"),
        (pc2_img, f"Axe factoriel 2 ({evr[1]*100:.2f} % d'inertie)"),
        (pc3_img, f"Axe factoriel 3 ({evr[2]*100:.2f} % d'inertie)"),
    ]):
        im = axes[idx].imshow(pc_im, cmap="gray")
        axes[idx].set_title(title)
        axes[idx].set_xlabel("X (pixels)")
        axes[idx].set_ylabel("Y (pixels)")
        plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04)

    plt.suptitle("Projections en niveaux de gris sur les 3 premiers axes factoriels", fontsize=13)
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "03_projections_niveaux_de_gris.png"), dpi=200)

    # 4.b Projection couleur (RGB) sur les 3 premiers axes factoriels (145 x 145 x 3)
    proj_3d = np.reshape(cc[:, :3], (h, w, 3))

    # Normalisation canal par canal (chaque axe utilise toute la dynamique [0, 1] de R, G, B)
    rgb_channel_norm = np.zeros_like(proj_3d, dtype=np.float32)
    for c in range(3):
        rgb_channel_norm[:, :, c] = normalize_minmax(proj_3d[:, :, c])

    # Normalisation globale (conserve les rapports d'amplitude entre PC1, PC2 et PC3)
    rgb_global_norm = normalize_minmax(proj_3d)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(pc1_img, cmap="gray")
    axes[0].set_title(f"Projection sur le 1er axe (Gris)\nInertie = {evr[0]*100:.2f} %")
    axes[0].set_xlabel("X (pixels)")
    axes[0].set_ylabel("Y (pixels)")

    axes[1].imshow(rgb_channel_norm)
    axes[1].set_title(f"Projection RGB sur les 3 premiers axes\n(Inertie cumulée = {cum_evr[2]*100:.2f} %)")
    axes[1].set_xlabel("X (pixels)")
    axes[1].set_ylabel("Y (pixels)")

    im_gt = axes[2].imshow(gt_map, cmap="nipy_spectral", interpolation="nearest")
    axes[2].set_title("Vérité terrain (16 classes + fond)")
    axes[2].set_xlabel("X (pixels)")
    axes[2].set_ylabel("Y (pixels)")
    plt.colorbar(im_gt, ax=axes[2], ticks=range(0, 17), fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "04_comparaison_projections_verite_terrain.png"), dpi=200)

    # =========================================================================
    # 5. Signature spectrale des axes factoriels
    # =========================================================================
    print("\n" + "=" * 70)
    print("5. SIGNATURE SPECTRALE DES AXES FACTORIELS")
    print("=" * 70)

    # Calcul des corrélations entre les variables initiales (bandes k=0..199) et les composantes Y_j
    # CORR(zeta_k, Y_j) = pca.components_[j, k] * sqrt(lambda_j / sigma_k^2)
    var_bandes = np.var(X, axis=0, ddof=1)
    sigma_bandes = np.sqrt(var_bandes)
    correlations = np.zeros((3, n_bands), dtype=np.float32)
    for j in range(3):
        lambda_j = pca.explained_variance_[j]
        correlations[j, :] = pca.components_[j, :] * np.sqrt(lambda_j) / sigma_bandes

    for j in range(3):
        comp = pca.components_[j, :]
        idx_max = int(np.argmax(np.abs(comp)))
        print(
            f"  Axe {j+1} : poids max en valeur absolue sur la bande {idx_max} "
            f"(coeff = {comp[idx_max]:.4f}, corrélation = {correlations[j, idx_max]:.4f})"
        )
        print(
            f"          Plage des coefficients du vecteur directeur : [{np.min(comp):.4f}, {np.max(comp):.4f}]"
        )

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    band_indices = np.arange(n_bands)

    # Graphique 1 : Vecteurs directeurs pca.components_[k, :] (demandé dans l'énoncé)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for k in range(3):
        axes[0].plot(
            band_indices,
            pca.components_[k, :],
            color=colors[k],
            linewidth=1.8,
            label=f"Axe {k+1} ({evr[k]*100:.2f} %)",
        )
    axes[0].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_title("Signature spectrale : vecteurs directeurs des 3 premiers axes (pca.components_[k, :])")
    axes[0].set_ylabel("Poids (coefficient du vecteur propre)")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(loc="upper right")

    # Graphique 2 : Corrélations CORR(zeta_k, Y_j) avec les longueurs d'onde initiales
    for k in range(3):
        axes[1].plot(
            band_indices,
            correlations[k, :],
            color=colors[k],
            linewidth=1.8,
            label=f"CORR(bandes, Axe {k+1})",
        )
    axes[1].axhline(0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_title("Corrélations entre les longueurs d'onde initiales et les 3 premiers axes factoriels")
    axes[1].set_xlabel("Indice de la bande spectrale (0 à 199)")
    axes[1].set_ylabel("Coefficient de corrélation [-1, 1]")
    axes[1].set_ylim(-1.05, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "05_signatures_spectrales_axes.png"), dpi=200)

    print(f"\nToutes les figures ont été sauvegardées dans le dossier '{FIG_DIR}/'.")
    # Affiche les fenêtres si exécuté dans un environnement graphique interactif
    if os.environ.get("DISPLAY") and not os.environ.get("MPLBACKEND", "").lower().startswith("agg"):
        plt.show()


if __name__ == "__main__":
    main()
