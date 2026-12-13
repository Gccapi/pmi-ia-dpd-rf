# Bilan Technique — Version 2.1 (V2.0 à V2.1)

**Projet Master (PMI) :** Apport de l'IA dans les systèmes embarqués radiofréquences  
**Axe d'étude :** Prédistorsion Numérique (DPD) hybride double boucle face à la dérive thermique des amplificateurs de puissance (PA)

---

## 1. Objectif de la V2.1
Lever une limite majeure des prédistorseurs classiques et *Full-IA* : la **dérive thermique** des composants RF. L'objectif est de concevoir et valider en simulation Python (`pa_thermal.py`) une architecture **hybride double boucle** compatible avec de fortes contraintes **SWaP** (*Size, Weight, and Power*), capable de maintenir la linéarité d'un PA lors de rafales de trafic sans nécessiter de capteur de température matériel ni de réestimation complète des coefficients.

---

## 2. Architecture de simulation et modèle IA retenus

### Chaîne RF et modèle thermique simulés (`pa_thermal.py`)
* **Signal d'entrée :** Trames **OFDM** (64-QAM, 48 sous-porteuses actives sur FFT 64, préfixe cyclique de 16 échantillons) suréchantillonnées ($\times 4$ à $61,44\text{ MS/s}$) avec un profil de trafic dynamique alternant phases de calme (RMS $0,12\text{ à }0,15$) et rafales de forte puissance (RMS $0,38\text{ à }0,42$).
* **Amplificateur de puissance thermique (`ThermalMemoryPA`) :** Modèle de Wiener combinant un filtre à mémoire électrique court-terme et des lois de compression AM/AM et de distorsion de phase AM/PM dont les paramètres dérivent dynamiquement avec la température interne $T(t)$. La dynamique thermique est régie par un modèle différentiel du premier ordre ($R_{\text{th}}, C_{\text{th}}$) piloté par la puissance moyenne dissipée par bloc.

### Architecture Hybride Double Boucle (Polynôme rapide + GRU lent)
Pour concilier précision RF et frugalité matérielle, le traitement est découplé en deux échelles de temps :
* **Boucle rapide (à la fréquence d'échantillonnage) :** Un polynôme à mémoire généralisé (**GMP** — `FastGMP`) assure la prédistorsion à chaque échantillon pour un coût fixé et déterministe de **~43 multiplications**, sans réseau de neurones sur le chemin critique RF.
* **Boucle lente (à l'échelle du bloc, toutes les $\approx 0,6\text{ à }0,8\text{ ms}$) :** Un réseau récurrent ultra-léger (**`SlowThermalGRU`**) agit comme un **capteur thermique virtuel**. Il prend en entrée l'historique de la puissance moyenne émise $P_{\text{tx}}$ et du facteur de crête (PAPR) par bloc (2 *features*), passe par une couche **GRU à 12 unités cachées** et une projection linéaire ($\approx 589$ paramètres, soit **~2,36 Ko** en `float32`), pour estimer l'état thermique interne et mettre à jour par régression affine les coefficients du polynôme GMP.
* **Coût calculatoire amorti :** Exécuté une seule fois par bloc de $38\,400$ échantillons, le surcoût du GRU tombe à **~0,014 opération MAC par échantillon**, conservant l'empreinte énergétique d'un simple polynôme.

---

## 3. Journal d'expérimentation et analyse comparative

| Version / Stratégie | Configuration testée | Comportement thermique & ACPR | Diagnostic et enseignement technique |
| :--- | :--- | :--- | :--- |
| **V2.0 (Référence figée)** | GMP calibré une seule fois à $T_{\text{amb}} = 25\,^\circ\text{C}$ | Chute moyenne de **~13 dB d'ACPR** lors des rafales ($-48,7\text{ dB}$ vs $-61,8\text{ dB}$) | **Échec en régime dynamique.** La montée en température modifie le gain et la compression AM/AM du PA, rendant les coefficients initiaux obsolètes. |
| **V2.0b (Baselines analytiques)** | GMP Oracle (ILA par bloc) vs GMP + Observateur RC (filtre 1er ordre) | Maintien de l'ACPR proche du plafond théorique ($< 1\text{ dB}$ d'écart si $R_{\text{th}}, C_{\text{th}}$ exacts) | **Plafond de référence établi.** Un modèle physique RC parfait suffit si le PA est idéalement connu et linéaire thermiquement. |
| **V2.1 (Hybride Double Boucle)** | GMP rapide + `SlowThermalGRU` (12 unités, sans capteur T°) | Stabilisation de l'ACPR et de l'EVM sur tout le profil de rafales sans réestimation ILA | **Faisabilité validée.** Le GRU reconstruit fidèlement la trajectoire thermique à partir du seul historique de puissance émise avec un coût amorti négligeable. |

---

## 4. Résultats clés (V2.1)
* **Maintien de la pureté spectrale (ACPR) :** Suppression de la remontée des lobes secondaires induite par l'échauffement lors des rafales de trafic haute puissance, sans interruption de service pour réétalonnage.
* **Découplage coût / fréquence d'échantillonnage :** Contrairement à une architecture *Full-IA* (V1.2) qui exécute le réseau de neurones à chaque échantillon RF, la double boucle cantonne l'IA à la constante de temps thermique (quelques centaines de Hz au lieu de plusieurs dizaines de MHz).
* **Intégration logicielle :** Code isolé sur une branche Git dédiée (`pa_thermal.py`) respectant les interfaces de métriques communes (ACPR, EVM, NMSE) pour une comparaison directe avec `dpd_ai.py`.

---

## 5. Limites de la V2.1 et perspectives (Suite de la V2)
La V2.1 valide le fonctionnement du capteur thermique virtuel sur un modèle de PA dont la loi thermique est stationnaire. Deux axes permettent de finaliser l'évaluation critique demandée :
1. **Tests de robustesse et généralisation (V2.1b) :** Évaluer le `SlowThermalGRU` face au filtre analytique RC sur des **PA jamais vus** (dispersion de fabrication de $\pm 20\,\%$ sur $R_{\text{th}}$ et $C_{\text{th}}$) et avec une dissipation non linéaire (rendement énergétique PAE variable selon le recul de puissance), afin de quantifier le gain réel de l'IA lorsque le modèle physique est imparfait.
2. **Bilan croisé SWaP (V1.2 vs V2.1) :** Comparer sur un même banc de test le compromis **ACPR / Complexité (MACs par échantillon et empreinte mémoire)** entre l'approche *Full-IA* rapide (RVTDNN résiduel) et l'approche *Hybride Double Boucle* (GMP + GRU lent) afin d'identifier les cibles matérielles (drone, avion, satellite) les plus pertinentes pour chaque architecture.
