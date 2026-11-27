# Compte Rendu de TP1 : Analyse de Données — Le Clustering (K-Means et CAH)

---

## 1. Introduction

En analyse de données et en apprentissage automatique (*Machine Learning*), le **clustering** (ou classification non supervisée / partitionnement de données) consiste à regrouper automatiquement un ensemble d'observations en différentes classes (ou *clusters*) sans disposer d'étiquettes préalables (*vérité terrain*). L'objectif fondamental est double :
1. **Maximiser l'homogénéité intra-classe** (minimiser l'inertie intra-classe), afin que les individus d'un même groupe présentent des caractéristiques aussi proches que possible.
2. **Maximiser l'hétérogénéité inter-classe** (maximiser l'inertie inter-classe), afin que les groupes formés soient nettement distincts les uns des autres.

Ce travail pratique explore, implémente et compare les deux grandes familles d'algorithmes de clustering à l'aide de l'écosystème scientifique Python (`numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`) :
- **Les méthodes par partitionnement direct (Centres mobiles / K-Means)**, qui cherchent itérativement à minimiser l'inertie intra-classe autour de $K$ centroïdes fixés *a priori*.
- **Les méthodes d'agrégation hiérarchique (Classification Ascendante Hiérarchique — CAH)**, qui construisent un arbre de fusions successives (dendrogramme) depuis les individus isolés jusqu'à une classe unique, selon une métrique de distance et un critère d'agrégation entre groupes (*lien simple*, *lien complet*, *lien moyen*, *critère de Ward*).

L'étude s'articule autour de quatre scripts Python couvrant un spectre complet d'applications :
1. **`exo1.1.py`** : Évaluation méthodologique et comparaison quantitative de K-Means et de la CAH sur un corpus synthétique composé de deux distributions gaussiennes bidimensionnelles.
2. **`exo2.1.py`** : Application de K-Means à la quantification vectorielle pour la réduction du nombre de couleurs d'une image matricielle (`visage.bmp`).
3. **`exo2.2-3.py`** : Analyse typologique d'un jeu de données climatiques réelles portant sur 35 villes européennes (`temperatures.csv`) par CAH et K-Means, avec projection et validation géographique.
4. **`exo3.py`** : Réalisation algorithmique « *from scratch* » de l'algorithme des centres mobiles (fonction `coalescence`) et étude de sa sensibilité à l'initialisation aléatoire.

---

## 2. Partie 1 : Étude sur un corpus synthétique gaussien (`exo1.1.py`)

### 2.1. Modélisation et propriétés des données simulées

Le script `exo1.1.py` génère un corpus synthétique reproductible (`seed=42`) de $N = 256$ individus dans $\mathbb{R}^2$, répartis équitablement en deux classes de $128$ individus suivant des lois normales bidimensionnelles $\mathcal{N}_2(\mu_i, \Sigma_i)$ :

- **Classe 1 ($128$ individus)** : Centrée en $\mu_1 = (2, 2)^T$ avec une matrice de covariance isotrope $\Sigma_1 = 2 I_2 = \begin{pmatrix} 2 & 0 \\ 0 & 2 \end{pmatrix}$, soit un écart-type $\sigma_1 = \sqrt{2} \approx 1.41$ sur chaque axe. Ce premier nuage est **compact**.
- **Classe 2 ($128$ individus)** : Centrée en $\mu_2 = (-4, -4)^T$ avec une matrice de covariance isotrope $\Sigma_2 = 6 I_2 = \begin{pmatrix} 6 & 0 \\ 0 & 6 \end{pmatrix}$, soit un écart-type $\sigma_2 = \sqrt{6} \approx 2.45$. Ce second nuage est **trois fois plus dispersé** en variance que le premier.

La distance euclidienne entre les deux centres théoriques vaut $\|\mu_1 - \mu_2\|_2 = \sqrt{(2 - (-4))^2 + (2 - (-4))^2} = \sqrt{72} \approx 8.49$. Bien que les centres soient bien espacés, la forte variance de la Classe 2 ($\sigma_2 \approx 2.45$) entraîne l'extension de sa queue de distribution en direction du premier quadrant, créant une zone de chevauchement léger avec la frontière de la Classe 1.

### 2.2. Analyse du clustering par K-Means et choix du nombre de classes $K$

L'algorithme `KMeans` de `scikit-learn` est exécuté pour $K \in \{2, 3, 4, 5, 6\}$ avec l'initialisation intelligente `init='k-means++'` et `n_init=10`. Trois métriques complémentaires sont relevées :
- **L'inertie intra-classe** (`kmeans.inertia_`) : Somme des distances quadratiques de chaque point au centroïde de son cluster $\sum_{k=1}^K \sum_{x_i \in C_k} \|x_i - \mu_k\|^2$.
- **Le coefficient de silhouette moyen** (`silhouette_score`) : Mesure intrinsèque comprise dans $[-1, 1]$ évaluant à quel point chaque point est plus proche de son propre cluster ($a(i)$) que du cluster voisin le plus proche ($b(i)$), définie par $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$.
- **L'indice de Rand ajusté (ARI — `adjusted_rand_score`)** : Mesure extrinsèque comparant la partition obtenue à la vérité terrain `true_labels` ($1 = $ accord parfait, $0 = $ partition aléatoire).

| Nombre de clusters $K$ | Inertie intra-classe | Coefficient de Silhouette | Score ARI (vs Vérité terrain) | Interprétation de la partition |
| :---: | :---: | :---: | :---: | :--- |
| **$K = 2$** | **$1898.20$** | **$0.6094$** *(Max)* | **$0.8784$** *(Max)* | Identification fidèle des 2 gaussiennes d'origine |
| **$K = 3$** | $1418.36$ | $0.5109$ | $0.7637$ | Classe 1 intacte ; Classe 2 scindée en 2 sous-groupes |
| **$K = 4$** | $1090.90$ | $0.5182$ | $0.6623$ | Classe 1 intacte ; Classe 2 fragmentée en 3 sous-groupes |
| **$K = 5$** | $908.81$ | $0.3576$ | $0.4317$ | Sur-segmentation des deux nuages (chute de la silhouette) |
| **$K = 6$** | $760.32$ | $0.3505$ | $0.3652$ | Sur-segmentation prononcée |

#### Interprétation approfondie des résultats de K-Means :
1. **Sélection du $K$ optimal** : L'inertie intra-classe décroît mécaniquement lorsque $K$ augmente (elle vaudrait $0$ pour $K = N$). Toutefois, la courbe d'inertie présente un ralentissement progressif (règle du coude) après $K=2$ et $K=3$. Le **coefficient de silhouette** lève toute ambiguïté en atteignant un maximum net à **$K = 2$ ($0.6094$)**, avant de chuter à $0.51$ pour $K \in \{3, 4\}$ puis à $0.35$ dès $K = 5$ (lorsque la Classe 1, pourtant compacte, commence elle aussi à être découpée). Le paramètre optimal est donc sans conteste **$K = 2$**.
2. **Explication géométrique de l'erreur résiduelle à $K = 2$ ($\text{ARI} = 0.8784$)** : Pourquoi K-Means n'atteint-il pas $\text{ARI} = 1.00$ pour $K = 2$ ? K-Means affecte chaque point au centroïde le plus proche au sens de la distance euclidienne standard, ce qui trace une frontière de décision linéaire à mi-distance des deux centroïdes (diagramme de Voronoï, qui fait implicitement l'hypothèse de clusters sphériques de **même variance**). Or, la Classe 2 a une variance trois fois plus grande ($\Sigma_2 = 6I_2$) que la Classe 1 ($\Sigma_1 = 2I_2$) : 8 points périphériques générés par la Classe 2 se retrouvent géométriquement plus proches de $(2,2)$ que de $(-4,-4)$ et sont donc rattachés à la Classe 1 (effectifs obtenus : $136$ et $120$ au lieu de $128$ et $128$).
3. **Rôle du paramètre `n_init`** : L'algorithme K-Means est une méthode de descente locale sensible à la position initiale des centroïdes. Le paramètre `n_init` fixe le nombre d'exécutions indépendantes avec des tirages initiaux différents ; l'algorithme ne conserve que la partition finale ayant la plus faible inertie. Avec `init='k-means++'` et deux nuages bien séparés ($K=2$), `n_init=1` et `n_init=10` convergent souvent vers le même optimum, mais pour $K \ge 3$ (où la Classe 2 est découpée sans frontière naturelle), augmenter `n_init` stabilise le résultat et évite les minima locaux dégradés.

### 2.3. Classification Ascendante Hiérarchique (CAH) et comparaison des critères d'agrégation

Dans la section 1.3 de `exo1.1.py`, la fonction `linkage` de `scipy.cluster.hierarchy` est d'abord appliquée avec le **lien complet** (`method='complete'`).
Pour obtenir automatiquement une coupure en $K = 3$ classes sans lecture manuelle, le script exploite la 3e colonne de la matrice de fusion `Z_complete[:, 2]` (qui stocke les hauteurs de fusion par ordre croissant) :

$$\text{seuil}_{K=3} = \frac{Z_{\text{complete}}[-2, 2] + Z_{\text{complete}}[-3, 2]}{2} = 12.908$$

Cette coupure horizontale intercepte exactement 3 branches verticales de l'arbre : l'une correspond à la Classe 1 entière, et les deux autres divisent la Classe 2 (plus étalée) en deux sous-clusters.

Ensuite, le script compare quantitativement les **quatre critères d'agrégation classiques** pour $K = 2$ clusters à l'aide de l'indice ARI :

| Critère d'agrégation (`method`) | Définition mathématique de la distance inter-clusters $D(A, B)$ | Score ARI ($K = 2$) | Analyse du comportement sur le corpus |
| :--- | :--- | :---: | :--- |
| **Lien simple (`single`)** | $\min_{x \in A, y \in B} \|x - y\|_2$ (voisins les plus proches) | $0.0001$ | **Échec total (effet de chaînage)** : les 2 classes sont fusionnées via des points intermédiaires ; 1 seul point aberrant (*outlier*) forme le 2e cluster (255 vs 1). |
| **Lien complet (`complete`)** | $\max_{x \in A, y \in B} \|x - y\|_2$ (diamètre maximal) | **$0.9844$** | **Quasi-parfait** (1 seul point mal classé sur 256) : favorise des clusters compacts et gère mieux l'asymétrie de diamètre entre les deux gaussiennes. |
| **Lien moyen (`average`)** | $\frac{1}{\|A\|\|B\|} \sum_{x \in A}\sum_{y \in B} \|x - y\|_2$ (moyenne des paires) | **$0.9844$** | **Quasi-parfait** : excellent compromis qui élimine l'effet de chaînage du lien simple tout en étant moins sensible aux valeurs extrêmes. |
| **Critère de Ward (`ward`)** | Augmentation de l'inertie intra-classe lors de la fusion | $0.9382$ | **Très performant** : supérieur à K-Means ($0.8784$), bien que sa tendance à équilibrer la variance des classes lui fasse commettre quelques erreurs à la frontière. |

Sur ce corpus asymétrique ($\Sigma_1 = 2I_2$ vs $\Sigma_2 = 6I_2$), la CAH avec **lien complet** ou **lien moyen** ($\text{ARI} = 0.9844$) surpasse nettement K-Means ($\text{ARI} = 0.8784$) et Ward ($\text{ARI} = 0.9382$). En effet, Ward et K-Means minimisent tous deux la variance intra-classe isotrope et tendent à créer des classes de tailles et de variances équilibrées, ce qui pénalise légèrement la frontière d'un cluster plus diffus.

---

## 3. Partie 2.1 : Réduction de couleurs d'une image par K-Means (`exo2.1.py`)

### 3.1. Transformation des données image et principe de codage-décodage

Le script `exo2.1.py` applique l'algorithme K-Means à la compression chromatique (quantification vectorielle) de l'image `visage.bmp` :
1. **Acquisition et structuration** : L'image couleur de dimensions $256 \times 256 \times 3$ (codée en RGB 24 bits, soit $256^3 = 16\,777\,216$ couleurs potentielles) est remodelée via `np.reshape(img, (h * w, c))` en une matrice d'apprentissage de **$N = 65\,536$ individus (pixels)** décrits par **$p = 3$ variables ($R, G, B \in [0, 255]$)**. Ainsi, la position spatiale $(x, y)$ du pixel est ignorée pendant le clustering : seule la densité des points dans le cube colorimétrique RGB 3D est partitionnée.
2. **Quantification (Codage / Décodage)** : Pour un nombre cible de couleurs $K \in \{2, 4, 16, 64\}$, K-Means identifie les $K$ centroïdes dans l'espace RGB (qui constituent la **palette optimale** de $K$ couleurs moyennes).
   - *Codage* : Chaque pixel $i$ est représenté uniquement par l'indice de sa classe `kmeans.labels_[i]` $\in \{0, \dots, K-1\}$, qui ne nécessite que $\log_2(K)$ bits par pixel au lieu de 24 bits.
   - *Décodage* : L'instruction vectorisée `kmeans.cluster_centers_[kmeans.labels_]` remplace instantanément chaque étiquette par le triplet $(R, G, B)$ de son centroïde, avant remise en forme 3D ($256 \times 256 \times 3$).

### 3.2. Analyse comparative en fonction du nombre de couleurs $K$

| Nombre de classes $K$ | Bits par pixel (hors palette) | Taux de réduction binaire | Qualité visuelle et analyse perceptive |
| :---: | :---: | :---: | :--- |
| **Image originale** | $24\text{ bits}$ | $1:1$ (Référence) | Dégradés continus sur la peau, l'éclairage et l'arrière-plan. |
| **$K = 2$** | $1\text{ bit}$ | $24:1$ ($95.8\%$ de réduction) | **Bichromie (effet pochoir)** : séparation binaire entre zones sombres et zones claires. Perte totale du modelé et des teintes du visage. |
| **$K = 4$** | $2\text{ bits}$ | $12:1$ ($91.7\%$ de réduction) | **Postérisation marquée** : apparition de 4 niveaux de luminance/teinte permettant de reconnaître le visage, mais présence de larges aplats artificiels (*faux contours*). |
| **$K = 16$** | $4\text{ bits}$ | $6:1$ ($83.3\%$ de réduction) | **Bonne fidélité structurelle** : les traits, les yeux et les ombres sont nets. Quelques bandes de quantification subsistent sur les joues et le front (zones à gradient doux). |
| **$K = 64$** | $6\text{ bits}$ | $4:1$ ($75.0\%$ de réduction) | **Qualité quasi-indiscernable de l'original** : les 64 centroïdes suffisent à échantillonner finement le sous-espace RGB réellement occupé par la photographie. |

Cette expérience démontre que les couleurs d'une photographie naturelle ne remplissent pas uniformément le cube RGB des 16,7 millions de couleurs, mais se concentrent le long de quelques variétés denses (teintes chair, ombres, fond). K-Means adapte dynamiquement la palette aux zones de forte densité chromatique de l'image.

---

## 4. Parties 2.2 à 2.4 : Clustering de données climatiques réelles (`exo2.2-3.py`)

### 4.1. Exploration et prétraitement du jeu de données `temperatures.csv`

Le fichier `temperatures.csv` contient $N = 35$ villes européennes décrites par 17 attributs : les températures moyennes des 12 mois de l'année (`Janvier` à `Decembre`), deux indicateurs agrégés (`Moyenne`, `Amplitude`) et trois attributs géographiques (`Latitude`, `Longitude`, `Region`).

Le script `exo2.2-3.py` applique deux opérations de prétraitement déterminantes :
1. **Filtrage des variables (`drop`)** : Suppression de `Region`, `Moyenne`, `Amplitude`, `Latitude` et `Longitude`.
   - *Justification méthodologique* : Conserver `Latitude` et `Longitude` forcerait un regroupement spatial direct au lieu d'un regroupement climatique ; les exclure permet au contraire de les utiliser *a posteriori* pour **valider géographiquement** la cohérence des clusters thermiques. De même, `Moyenne` et `Amplitude` sont des combinaisons directes des 12 mois et introduiraient une colinéarité redondante.
2. **Centrage-réduction (`scale(data)`)** : Chaque variable mensuelle est normalisée pour avoir une moyenne nulle et une variance unitaire. Sans cette étape, les mois d'hiver (où l'écart inter-villes dépasse $20^\circ\text{C}$, de $-9.3^\circ\text{C}$ à Moscou à $+10.7^\circ\text{C}$ à Séville en janvier) pèseraient beaucoup plus lourd dans la distance euclidienne que les mois d'été ou d'intersaison.

### 4.2. Classification Ascendante Hiérarchique (CAH — Méthode de Ward)

L'arbre hiérarchique est construit avec le critère de Ward (`method='ward', metric='euclidean'`). Le dendrogramme met en évidence des sauts de hauteur très nets entre les grandes branches climatiques. Avec le seuil de coupure fixé à `seuil_cah = 10`, la fonction `fcluster` extrait **3 grandes classes climatiques** :

| Classe CAH (Seuil = 10) | Effectif | Villes appartenant à la classe | Profil climatique associé |
| :--- | :---: | :--- | :--- |
| **Classe 1 (Sud / Chaud)** | **11 villes** | *Athènes, Barcelone, Bordeaux, Budapest, Gênes, Lisbonne, Madrid, Milan, Palerme, Rome, Séville* | **Climat méditerranéen et tempéré chaud** : étés chauds à très chauds ($20^\circ\text{C}$ à $27.4^\circ\text{C}$) et moyennes annuelles élevées ($10.9^\circ\text{C}$ à $18.2^\circ\text{C}$). |
| **Classe 2 (Nord-Est / Froid)** | **7 villes** | *Helsinki, Minsk, Moscou, Oslo, Reykjavik, St. Pétersbourg, Stockholm* | **Climat boréal, subarctique et continental froid** : moyennes annuelles basses ($4.5^\circ\text{C}$ à $5.8^\circ\text{C}$), hivers rigoureux (jusqu'à $-9.3^\circ\text{C}$) ou étés très frais (*Reykjavik* à $11.1^\circ\text{C}$). |
| **Classe 3 (Ouest & Centre)** | **17 villes** | *Amsterdam, Anvers, Berlin, Bruxelles, Copenhague, Cracovie, Dublin, Édimbourg, Francfort, Genève, Kiev, Londres, Paris, Prague, Sarajevo, Sofia, Zurich* | **Climat océanique et semi-continental d'Europe moyenne** : températures modérées toute l'année (moyennes annuelles entre $7.1^\circ\text{C}$ et $11.2^\circ\text{C}$). |

### 4.3. Méthode des K-Means et sélection par la règle du coude

La méthode K-Means est évaluée pour $K \in \{2, \dots, 10\}$ afin de tracer la courbe d'inertie intra-classe :

| $K$ | $2$ | $3$ | **$4$** | $5$ | $6$ | $7$ | $8$ | $9$ | $10$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Inertie intra-classe** | $149.42$ | $86.69$ | **$65.18$** | $50.82$ | $37.95$ | $32.63$ | $27.20$ | $22.39$ | $19.42$ |
| **Score de Silhouette** | $0.5579$ | $0.4853$ | **$0.4386$** | $0.4348$ | $0.4197$ | $0.3870$ | $0.3634$ | $0.3903$ | $0.3757$ |

L'inertie connaît une chute très brutale entre $K=2$ ($149.42$) et $K=3$ ($86.69$), puis une nouvelle réduction notable à **$K=4$ ($65.18$)** avant d'entrer dans un régime de décroissance quasi-linéaire. Le choix de **$K = 4$** retenu dans le script offre un découpage climatique particulièrement fin et interprétable :

1. **Cluster 0 — Climat Nordique et Continental Froid (8 villes)** : *Helsinki, Kiev, Minsk, Moscou, Oslo, Reykjavik, St. Pétersbourg, Stockholm*. On retrouve exactement les 7 villes de la Classe 2 de la CAH, auxquelles s'ajoute **Kiev** (qui bascule de la classe centrale vers la classe froide en raison de ses hivers rigoureux à $-5.9^\circ\text{C}$ et de sa forte amplitude de $25.3^\circ\text{C}$).
2. **Cluster 1 — Climat Tempéré Chaud à Tendance Continentale / Intérieure (4 villes)** : *Bordeaux, Budapest, Madrid, Milan*. Ce nouveau cluster extrait les villes de la Classe 1 de la CAH qui connaissent des étés chauds mais des **hivers beaucoup plus frais** que le littoral méditerranéen ($-1.1^\circ\text{C}$ à Budapest, $+1.1^\circ\text{C}$ à Milan, $+5.0^\circ\text{C}$ à Madrid en janvier, soit une forte amplitude thermique de $19.7^\circ\text{C}$ à $23.1^\circ\text{C}$, ou une douceur océanique intermédiaire pour Bordeaux).
3. **Cluster 2 — Climat Océanique et Semi-Continental d'Europe Moyenne (16 villes)** : *Amsterdam, Anvers, Berlin, Bruxelles, Copenhague, Cracovie, Dublin, Édimbourg, Francfort, Genève, Londres, Paris, Prague, Sarajevo, Sofia, Zurich*. Identique à la Classe 3 de la CAH (hors Kiev).
4. **Cluster 3 — Climat Méditerranéen Franc (7 villes)** : *Athènes, Barcelone, Gênes, Lisbonne, Palerme, Rome, Séville*. Villes côtières ou méridionales cumulant des hivers très doux ($>7^\circ\text{C}$ à $10.7^\circ\text{C}$ en janvier) et des étés très chauds ($21.5^\circ\text{C}$ à $27.4^\circ\text{C}$).

### 4.4. Comparaison CAH vs K-Means et interprétation géographique

- **Concordance élevée entre les deux méthodes** : L'indice de Rand ajusté entre la partition CAH (3 classes au seuil 10) et la partition K-Means ($K=4$) s'élève à **$\text{ARI} = 0.8056$**. Par ailleurs, si l'on abaisse le seuil du dendrogramme de Ward dans la CAH (autour de $y = 6.5$) pour obtenir 4 classes, les partitions CAH et K-Means deviennent quasi-identiques.
- **Validation sur la carte géographique `(Longitude, Latitude)`** : La projection spatiale des classes démontre que les courbes mensuelles de température contiennent implicitement l'information géographique européenne selon deux axes physiques :
  - **Un gradient latitudinal (Nord $\leftrightarrow$ Sud)** gouvernant l'ensoleillement moyen et opposant la Scandinavie/Russie au bassin méditerranéen.
  - **Un gradient longitudinal de continentalité (Ouest océanique $\leftrightarrow$ Est continental)** gouvernant l'amplitude thermique annuelle (ex. Dublin à l'Ouest a une amplitude de seulement $10.2^\circ\text{C}$ grâce à l'effet tampon de l'Atlantique, contre $27.6^\circ\text{C}$ à Moscou à l'Est).

---

## 5. Partie 3 : Réalisation algorithmique de K-Means (`exo3.py`)

### 5.1. Architecture de la fonction `coalescence(x, K, g)`

Le script `exo3.py` réimplémente intégralement l'algorithme des centres mobiles sans recourir à `scikit-learn`. À partir de la matrice des observations $x \in \mathbb{R}^{N \times 2}$, du nombre de classes $K$ et des centres initiaux $g \in \mathbb{R}^{K \times 2}$, la boucle `while True` alterne deux phases jusqu'à convergence :

1. **Phase d'affectation (Partitionnement de Voronoï)** : Pour chaque classe $i \in \{0, \dots, K-1\}$, la distance quadratique définie dans l'énoncé par $d(x_1, x_2) = (x_1 - x_2)^T(x_1 - x_2)$ est évaluée de manière vectorisée sur l'ensemble des $N$ individus :
   ```python
   diff = x - g2[i, :]
   distances[:, i] = np.sum(diff**2, axis=1)
   ```
   Chaque individu est ensuite affecté à la classe minimisant cette distance via `new_clas = np.argmin(distances, axis=1)`.
2. **Critère d'arrêt (Convergence exacte)** : L'algorithme s'arrête dès que le vecteur d'affectation est stationnaire entre deux itérations successives (`if np.array_equal(clas, new_clas): break`). L'inertie intra-classe décroissant au sens large à chaque étape sur un nombre fini de partitions possibles ($K^N$), la convergence en un nombre fini d'itérations est mathématiquement garantie.
3. **Phase de mise à jour (Recalcul des centres de gravité)** : Chaque centroïde `g2[i, :]` est mis à jour avec le barycentre arithmétique `np.mean(points_classe, axis=0)` des individus rattachés à la classe $i$. Une condition de sécurité (`if len(points_classe) > 0`) protège l'algorithme contre une erreur `NaN` (division par zéro) dans le cas où un cluster se viderait entièrement au cours des itérations.

### 5.2. Analyse des tests répétés et sensibilité à l'initialisation aléatoire

Dans la seconde partie de `exo3.py`, le corpus bigaussien de la Partie 1 ($N = 256$, centres $(2,2)$ et $(-4,-4)$) est régénéré et l'algorithme `coalescence` est testé sur `nb_tests = 3` exécutions successives en tirant aléatoirement $K = 2$ individus distincts du nuage comme centres initiaux (`rng.choice(x_data.shape[0], size=K_test, replace=False)`).

| Essai (Graine 42) | Centres initiaux tirés au hasard $g_{\text{initial}}$ | Centres finaux après convergence $g_2$ | Effectifs des classes | Score ARI |
| :---: | :---: | :---: | :---: | :---: |
| **Test n°1** | $(-6.87, -5.27)$ et $(-4.70, -3.55)$ *(tous deux dans la Classe 2)* | $(-4.14, -4.27)$ et $(1.76, 1.82)$ | $120$ et $136$ | **$0.8784$** |
| **Test n°2** | $(-0.04, -9.05)$ et $(-0.76, 0.16)$ *(périphérie / zone intermédiaire)* | $(-4.14, -4.27)$ et $(1.76, 1.82)$ | $120$ et $136$ | **$0.8784$** |
| **Test n°3** | $(-3.87, -4.00)$ et $(-7.92, -5.95)$ *(tous deux dans la Classe 2)* | $(1.76, 1.82)$ et $(-4.14, -4.27)$ | $136$ et $120$ | **$0.8784$** |

#### Enseignements tirés de ces résultats :
- **Attraction vers les barycentres empiriques** : Même lorsque les deux germes initiaux tombent par malchance dans le même nuage (Tests n°1 et n°3 où les deux croix noires sont situées dans la Classe 2 autour de $(-4, -4)$), la médiatrice séparant ces deux germes place l'intégralité du nuage de la Classe 1 du côté du germe le moins négatif. Dès la première mise à jour, ce centroïde est fortement attiré vers le premier quadrant, puis converge en quelques itérations vers le barycentre empirique de la Classe 1, $(1.76, 1.82)$, tandis que l'autre se stabilise sur $(-4.14, -4.27)$.
- **Équivalence exacte avec `scikit-learn`** : Les centroïdes finaux et le score $\text{ARI} = 0.8784$ sont strictement identiques à ceux obtenus avec `sklearn.cluster.KMeans` en Partie 1.2, ce qui valide l'implémentation de `coalescence`.
- **Invariance par permutation des étiquettes** : D'un test à l'autre (ex. Test n°1 vs Test n°3), les couleurs des deux clusters peuvent s'inverser (`Classe 0` $\leftrightarrow$ `Classe 1`) selon l'ordre initial des deux germes tirés au hasard. En apprentissage non supervisé, les numéros de classes sont de simples identifiants symboliques sans ordre intrinsèque.
- **Limites de l'initialisation purement aléatoire** : Si la convergence est ici très robuste parce que $K=2$ et que les deux gaussiennes sont bien séparées, un tirage uniforme de $K$ points (méthode de Forgy) peut converger vers des minima locaux sous-optimaux dès que $K$ augmente ou que des clusters de densités très différentes coexistent — d'où l'intérêt de l'heuristique `k-means++` (qui sélectionne des germes initiaux éloignés les uns des autres avec une probabilité proportionnelle à $D(x)^2$) et des relances multiples `n_init`.

---

## 6. Conclusion

Ce TP a permis de mettre en œuvre, d'évaluer et de comparer les méthodes de partitionnement (**K-Means**, via `scikit-learn` puis programmé de zéro avec `coalescence`) et les méthodes hiérarchiques (**CAH**) sur des données synthétiques, des données d'images et des relevés climatiques réels.

| Critère de comparaison | Méthode des K-Means (`KMeans` / `coalescence`) | Classification Ascendante Hiérarchique (`CAH`) |
| :--- | :--- | :--- |
| **Paramétrage initial** | Nécessite de fixer le nombre de classes $K$ *a priori* (aidé par la règle du coude et le score de silhouette). | Ne nécessite pas de fixer $K$ *a priori* : le dendrogramme offre une vue multi-échelle complète avant le choix du seuil. |
| **Déterminisme & Initialisation** | Algorithme **stochastique** dépendant des centroïdes initiaux (nécessite `k-means++` et `n_init > 1`). | Algorithme **totalement déterministe** pour une métrique et un critère d'agrégation donnés. |
| **Complexité algorithmique** | **Très rapide** : $\mathcal{O}(N \cdot K \cdot p \cdot I)$, linéaire en $N$. Adapté aux grands volumes (ex. les $65\,536$ pixels de `visage.bmp`). | **Coûteuse** : $\mathcal{O}(N^2 \log N)$ à $\mathcal{O}(N^3)$ en temps et $\mathcal{O}(N^2)$ en mémoire (matrice de distances). Idéale pour $N$ petit à modéré (ex. $N=35$ villes ou $N=256$). |
| **Géométrie des clusters** | Favorise des clusters **sphériques / convexes de variances proches** (frontières linéaires de Voronoï). | Dépend du critère choisi : `complete` et `average` gèrent mieux des variances asymétriques ($\text{ARI} = 0.9844$ en Partie 1) ; `single` souffre de l'effet de chaînage ($\text{ARI} = 0.0001$). |

En conclusion, il n'existe pas d'algorithme de clustering universellement supérieur, mais une complémentarité forte selon la nature et la volumétrie des données :
1. Sur des **jeux de données de taille modérée à forte exigence d'interprétabilité** (comme la typologie climatique des 35 villes européennes de `exo2.2-3.py` ou l'étude des 256 points gaussiens de `exo1.1.py`), la **CAH** (couplée au critère de Ward, au lien complet ou au lien moyen) permet de visualiser la hiérarchie complète des proximités et d'identifier le nombre naturel de groupes, que K-Means vient ensuite consolider.
2. Sur des **volumes de données massifs** (comme les $65\,536$ pixels de `exo2.1.py` où une matrice de dissimilarité CAH de $65\,536^2 \approx 4.3 \times 10^9$ entrées serait rédhibitoire en mémoire), **K-Means** s'impose par sa rapidité linéaire et son efficacité pour la quantification vectorielle.
3. Enfin, la qualité de tout clustering dépend crucialement du **prétraitement des données** (sélection pertinente des variables et normalisation par centrage-réduction `scale` pour neutraliser les différences d'unités ou d'amplitudes saisonnières) ainsi que de l'utilisation conjointe d'indicateurs de validation internes (inertie, silhouette) et externes (ARI, projection géographique).
