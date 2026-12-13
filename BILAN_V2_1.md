# Bilan Technique — Version 2.1 (V2.0 à V2.1)

**Projet Master (PMI) :** Apport de l'IA dans les systèmes embarqués radiofréquences  
**Axe d'étude :** Prédistorsion Numérique (DPD) hybride double boucle face à la dérive thermique des amplificateurs de puissance (PA)

---

## 1. Objectif de la V2.1
Lever une limite majeure des prédistorseurs classiques et *Full-IA* : la **dérive thermique** des composants RF. L'objectif est de concevoir et valider en simulation Python (`pa_thermal.py`) une architecture **hybride double boucle** compatible avec de fortes contraintes **SWaP** (*Size, Weight, and Power*), capable de maintenir la linéarité d'un PA lors de rafales de trafic sans nécessiter de capteur de température matériel ni de réestimation complète des coefficients.

---

## 2. Architecture de simulation et modèle IA retenus

### Chaîne RF et modèle thermique simulés (`pa_thermal.py`)
* **Signal d'entrée :** Trames **OFDM** (64-QAM, 48 sous-porteuses actives sur FFT 64, préfixe cyclique de 16 échantillons) suréchantillonnées ($\times 4$ à $61,44\text{ MS/s}$) avec un profil de trafic dynamique de $100$ blocs alternant phases de calme (RMS $0,20\text{ à }0,25$) et rafales de forte puissance (RMS $0,40\text{ à }0,42$).
* **Amplificateur de puissance thermique (`ThermalMemoryPA`) :** Modèle de Wiener associant un filtre à mémoire électrique court-terme à une caractéristique non linéaire de **Rapp** (saturation douce AM/AM) et une distorsion de phase AM/PM. Les paramètres ($g_{\text{lin}}, A_{\text{sat}}, \Phi_{\text{max}}$) dérivent dynamiquement avec la température interne $T(t)$, régie par un modèle thermique du premier ordre ($R_{\text{th}} = 150\,^\circ\text{C/W}, C_{\text{th}} = 0,005\text{ J/}^\circ\text{C}$) piloté par la puissance moyenne dissipée par bloc.

### Architecture Hybride Double Boucle (Polynôme rapide + GRU lent)
Pour concilier précision RF et frugalité matérielle, le traitement est découplé en deux échelles de temps :
* **Boucle rapide (à la fréquence d'échantillonnage) :** Un polynôme à mémoire généralisé (**GMP** — `FastGMP`) assure la prédistorsion à chaque échantillon pour un coût fixé et déterministe de **~43 multiplications**, sans réseau de neurones sur le chemin critique RF.
* **Boucle lente (à l'échelle du bloc, toutes les $\approx 0,625\text{ ms}$) :** Un réseau récurrent ultra-léger (**`SlowThermalGRU`**) agit comme un **capteur thermique virtuel**. Il prend en entrée l'historique de la puissance moyenne émise $P_{\text{tx}}$ et du facteur de crête (PAPR) par bloc (2 *features*), passe par une couche **GRU à 12 unités cachées** et une projection linéaire ($\approx 589$ paramètres, soit **~2,36 Ko** en `float32`), pour estimer la température interne et mettre à jour les coefficients du polynôme GMP.
* **Coût calculatoire amorti :** Exécuté une seule fois par bloc de $38\,400$ échantillons, le surcoût du GRU tombe à **~0,014 opération MAC par échantillon**, conservant l'empreinte énergétique d'un simple polynôme.

---

## 3. Journal d'expérimentation et analyse comparative (V2.1a)

Les mesures ci-dessous correspondent à l'ACPR moyen (bande utile $11,5\text{ MHz}$, canal adjacent à $16\text{ MHz}$) relevé sur un scénario thermique complet de $100$ blocs :

| Stratégie évaluée | Configuration | ACPR moyen | Gain vs PA seul | Diagnostic et enseignement technique |
| :--- | :--- | :---: | :---: | :--- |
| **Sans DPD (PA seul)** | Amplificateur thermique non linéarisé | **-40,14 dBc** | Référence | Forte remontée spectrale hors-bande lors des rafales de puissance. |
| **GMP Figé ($25\,^\circ\text{C}$)** | Polynôme calibré à froid uniquement | **-53,07 dBc** | **+12,93 dB** | Très efficace en régime nominal, mais subit une dégradation progressive lors de la montée en température. |
| **GMP Oracle (ILA)** | Réestimation idéale par moindres carrés à chaque bloc | **-53,56 dBc** | **+13,42 dB** | **Plafond théorique.** Compense intégralement la dérive thermique mais nécessite une boucle de retour RF permanente. |
| **GMP + Filtre RC** | Observateur physique 1er ordre + loi affine $w(T)$ | **-52,92 dBc** | **+12,78 dB** | Reconstruit fidèlement la température, mais l'interpolation linéaire des coefficients GMP limite la précision finale. |
| **GMP + GRU Lent (IA)** | Capteur virtuel `SlowThermalGRU` + loi affine $w(T)$ | **-52,93 dBc** | **+12,79 dB** | **Faisabilité validée.** Le GRU égale l'observateur analytique RC sans connaître le modèle physique du PA ni capteur de température. |

### Verrous techniques résolus et enseignements de la V2.1a
1. **Alignement fréquentiel de l'ACPR et dynamique d'apprentissage :** La mesure initiale à $12\text{ MHz}$ chevauchait la bande OFDM utile ($15,36\text{ MHz}$ suréchantillonnée $\times 4$), faussant l'ACPR à $-14\text{ dBc}$. Le recalage à $16\text{ MHz}$ et l'entraînement ILA sur un signal pleine dynamique ($\text{RMS} = 0,42$) ont rétabli un gain de linéarisation de plus de **13 dB**.
2. **Stabilité du modèle PA sur les crêtes OFDM :** Le passage d'un modèle polynomial pur à un modèle de saturation douce de **Rapp** a éliminé l'inversion artificielle de gain sur les fortes crêtes de l'OFDM ($\text{PAPR} \approx 10\text{ dB}$).
3. **Non-linéarité de la trajectoire des coefficients $w(T)$ :** L'écart résiduel de $\approx 0,63\text{ dB}$ entre l'Oracle ($-53,56\text{ dBc}$) et les approches à capteur virtuel ($-52,93\text{ dBc}$) montre que les coefficients inverses du GMP n'évoluent pas strictement linéairement entre $25\,^\circ\text{C}$ et $65\,^\circ\text{C}$.

---

## 4. Résultats clés (V2.1a)
* **Gain spectral validé :** Réduction de **+12,8 dB à +13,4 dB** des lobes secondaires adjacents par rapport au PA seul.
* **Équivalence IA / Modèle physique sans capteur :** Le `SlowThermalGRU` atteint exactement les mêmes performances que l'observateur analytique RC ($-52,93\text{ dBc}$ vs $-52,92\text{ dBc}$) en s'appuyant uniquement sur l'historique du signal numérique émis.
* **Frugalité matérielle :** Coût calculatoire amorti quasi nul (**~0,014 MAC/échantillon** pour la boucle lente), rendant l'architecture directement embarquable sur drone, avion ou satellite sous fortes contraintes SWaP.

---

## 5. Perspectives immédiates (V2.1b — Suite des expérimentations)
1. **Interpolation d'ordre supérieur (quadratique) de $w(T)$ :** Remplacer la loi affine entre deux températures par une régression polynomiale de degré 2 sur trois points de calibration afin de combler les $0,63\text{ dB}$ d'écart avec l'Oracle.
2. **Analyse au pic thermique et tests de robustesse :** Isoler l'ACPR au sommet de la rampe thermique (blocs 42 à 50) et évaluer le `SlowThermalGRU` face au filtre RC lorsque les paramètres thermiques du PA réel ($R_{\text{th}}, C_{\text{th}}$) présentent une dispersion de $\pm 25\,\%$ par rapport au modèle nominal.
3. **Bilan croisé V1.2 vs V2.1 :** Comparer sur un critère unifié (**ACPR / MACs par échantillon / Mémoire**) l'approche *Full-IA* rapide (RVTDNN résiduel) et l'approche *Hybride Double Boucle* (GMP + GRU lent).
