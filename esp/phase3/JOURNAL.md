# Journal Phase 3 : collecte personnelle, entraînement, évaluation (système 1)

Reproduction de Strohmayer & Kampel (arXiv 2401.01388). Système 1 = 2 ESP32-S3-DevKitC-1 nues, sans réflecteur.
Tout ce qui concerne la Phase 3 est dans `~/esp/phase3/`. Le dépôt `wallhack1.8k` (Phase 1) n'est pas modifié.

---

## Étape 1 : comparaison des formats (01/12/2026)

### Mes CSV (`~/esp/data`, analysés le 01/12)

| Fichiers | Lignes rejetées | Débit | Trous > 50 ms |
|---|---|---|---|
| `demo_*`, `nlos_*`, `test_vide` | 0 | 90,7-90,9 paquets/s (dt médian 11 ms) | 0 |
| `marche_20s` | 17 JSON invalides + 8 de taille ≠ 256 | 74 paquets/s | 24 |
| `vide_20s` | 13 JSON invalides + 7 de taille ≠ 256 | 66 paquets/s | 28 |

- Les lignes de taille ≠ 256 ont un JSON valide mais des valeurs jusqu'à ±2066 (hors de l'intervalle d'un int8) :
  probablement deux lignes série collées. **Règle : rejeter JSON invalide ET taille ≠ 256.**
- Valeurs des fichiers propres : -115 à 117 (int8).
- Sous-porteuses non nulles (> 50 % des paquets) : **1-26 et 38-63** (L-LTF, 52) ; 65-92 et 100-127 (HT-LTF, 56).
- Convention complexe chez moi : paire `(v[2k], v[2k+1])`. Vérifié : avec elle, l'indice 0 (DC) et 27-37 sont
  exactement nuls.

### Loader Wallhack (`wallhack1.8k/datasets.py`, code d'origine de J. Strohmayer, commit `a7720e1`)

- Lit les indices **6-31 et 33-58**, avec `complex(v[2i], v[2i-1])` (paire décalée d'un cran par rapport à la mienne).
- Fenêtre de taille impaire imposée (`assert ws % 2 == 1`), 401 par défaut, glissante au pas de 1.

### Décisions (prises par Amara le 01/12)

- **A. Ordre des sous-porteuses** : pour mes données, ordre des fréquences = indices **38-63 puis 1-26**
  (hypothèse : Wallhack stocke −26…−1, DC, +1…+26 ; ESP-IDF stocke DC, +1…+26, −26…−1).
  **À vérifier** sur un CSV brut Wallhack : zéros attendus aux indices 0-5, 32, 59-63. *Statut : en attente du CSV.*
- **B. Convention complexe** : le loader Wallhack n'est pas modifié (il a reproduit la Table II). Mes données :
  `(2k, 2k+1)`. Amplitude = `hypot(v[2k], v[2k+1])`.
- **C. Fenêtres** : rééchantillonnage à **100 Hz** sur `local_timestamp`, fenêtres de **401 points** (≈ 4 s).
- **D. Recette d'entraînement : celle du paper** (Adam lr 1e-4, batch 16, 400 epochs, échantillonneur équilibré,
  rotation circulaire en temps, 10 runs, meilleur modèle choisi sur la validation, filtre de Hampel), avec un
  **découpage par session** pour mes données. Note : le script de Phase 1 (`trainEfficientNetV2-small.py`)
  diffère (lr 1e-3, un seul run, pas d'augmentation ni d'échantillonneur équilibré, découpage 8:1:1 contigu).
- **E. `best_model.pth`** : machine et réglages (scénario, antenne, epochs) à demander au binôme. *Statut : en attente.*

---

## Étape 2 : collecte guidée (`collect.py`, 01/12/2026)

### Ce que fait le script

- Une **session** = une passe sur les 3 classes, dans un scénario (`los` / `nlos`) et une zone.
  Classes : 0 = `vide` (aucune présence), 1 = `marche`, 2 = `marchebras` (marche + gestes des bras).
- **Ordre des classes tiré au hasard à chaque session** : sinon une dérive lente (batterie de l'émetteur,
  température, porte ouverte) serait confondue avec la classe.
- Annonce de la consigne, attente de « Entrée », compte à rebours, enregistrement de durée + 2 × coupe.
- **Coupe** (`--trim`, 3 s par défaut) des premières et dernières secondes, calculée sur `local_timestamp`
  (temps du récepteur, pas du PC) : retire l'entrée et la sortie de la personne.
- **Deux fichiers** par enregistrement : `data/raw/<nom>.csv` (toutes les lignes reçues, rien n'est jeté, pour
  pouvoir refaire le traitement) et `data/<nom>.csv` (lignes valides, coupées, colonne `class` ajoutée, même
  format que `record.py`).
- Nom : `<scénario>_<zone>_<activité>_s<session>.csv`, ex. `los_z1_marche_s03.csv`. Un fichier existant n'est
  jamais écrasé.
- `data/sessions.csv` : une ligne par enregistrement (reçus, gardés, rejets par motif, débit, dt max, trous,
  sauts de timestamp, fenêtres de 4 s, participant).
- **Sauts de `local_timestamp`** (retour en arrière ou saut > 1 s : redémarrage du récepteur, débordement du
  compteur 32 bits après ≈ 71 min) : comptés, l'enregistrement est gardé mais ses fenêtres ne sont pas comptées.
- **Accord** : pour les classes 1 et 2, le script demande si le participant a donné son accord et s'arrête sinon.
  Les participants sont notés par un pseudonyme (P1, P2…), jamais par leur nom.

### Testé (sans matériel, par rejeu de `marche_20s.csv`, `--replay`)

- Rejets comptés par motif (JSON, taille), coupe correcte, alerte débit bas et trous, alerte saut de timestamp,
  refus d'accord → aucun enregistrement. Pas encore testé sur le port série réel (récepteur non branché le 01/12).

### Plan de collecte proposé (objectif : ≥ 100 fenêtres de 4 s par classe)

- 60 s gardées par enregistrement = 15 fenêtres de 4 s sans chevauchement.
- **4 sessions LOS + 4 sessions NLOS** (même zone `z1`) → 8 × 15 = **120 fenêtres par classe** (60 LOS, 60 NLOS).
- Une session ≈ 3 × 66 s d'enregistrement + mise en place ≈ 6-8 min. Total ≈ 1 h.
- Si possible, répartir les sessions sur au moins deux moments différents (pas toutes d'affilée), pour que le test
  par session mesure une vraie généralisation.
- Commande type :
  `python3 collect.py --scenario los --zone z1 --session 1 --participant P1`

---

## Étape 3 : construction du dataset (`build_dataset.py`, 01/12/2026)

Environnement : `~/esp/phase3/.venv` (numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib, pyserial), créé le 01/12.
Commande : `.venv/bin/python build_dataset.py` (lit `data/`, écrit `dataset/`).

### Vérification de l'ordre des sous-porteuses sur mes données (01/12)

Amplitude moyenne par sous-porteuse (`demo_vide`, `nlos_vide`, `demo_marche`) :
écart moyen entre voisines 0,1-0,4 ; |indice 63 − indice 1| = 0,1-0,7 ; |indice 26 − indice 38| = 4,1-9,3.
→ 63 et 1 sont voisines en fréquence (−1 et +1 autour du DC), 26 et 38 sont aux deux bords (+26 et −26).
L'ordre **38-63 puis 1-26** donne un spectre continu. Cela confirme l'ordre ESP-IDF chez moi ; que Wallhack range
ses sous-porteuses dans l'ordre des fréquences reste **à vérifier sur son CSV**.

### Chaîne de traitement, dans cet ordre

1. Rejet des lignes : JSON invalide, taille ≠ 256, timestamp illisible (comptés par motif).
2. Amplitude des 52 sous-porteuses, ordre 38-63 puis 1-26, `hypot(v[2k], v[2k+1])`.
3. Segments coupés aux sauts de `local_timestamp` (retour en arrière ou saut > 1 s).
4. **Filtre de Hampel sur les paquets bruts** (avant rééchantillonnage, pour qu'une pointe ne soit pas étalée
   par l'interpolation), par sous-porteuse.
5. Rééchantillonnage linéaire à **100 Hz** sur `local_timestamp`.
6. Fenêtres de **401 points** au pas de 1. Fenêtre valide si elle tient dans un segment et ne contient aucun point
   situé dans un trou de plus de **100 ms** entre deux paquets réels (environ 9 paquets manquants à 91 Hz).
   Format donné au modèle : `[1, 52, 401]`, comme le loader Wallhack.

### Choix des paramètres du filtre de Hampel (non précisés dans le paper)

Mesures sur mes CSV (pourcentage de points remplacés) :

| Réglage | demo_vide | nlos_vide | demo_marche | nlos_marche | vide_20s (corrompu) |
|---|---|---|---|---|---|
| k=5, 3σ (Hampel classique) | 3,05 % | 5,62 % | 2,33 % | 4,34 % | 2,93 % |
| k=15, 4σ | 0,40 % | 1,72 % | 0,30 % | 0,82 % | – |
| **k=5, 3σ, σ_min = 1** | **0,71 %** | **0,00 %** | **0,16 %** | **0,00 %** | **2,93 %** |

- Avec un bruit gaussien, 3σ devrait remplacer environ 0,3 % des points. Les 2-6 % du Hampel classique viennent de la
  **quantification** : les amplitudes sont calculées à partir d'entiers int8, et le MAD médian vaut 0,3-0,7
  (moins d'un pas). Le filtre prenait le bruit de quantification pour des valeurs aberrantes.
- **Choix : k = 5 paquets** (fenêtre de 11 paquets ≈ 0,12 s, assez courte pour ne pas lisser la marche),
  **3σ**, σ estimé par 1,4826 × MAD avec un **plancher σ_min = 1 unité d'amplitude**.
- Résultat : 0-0,7 % sur les fichiers propres, 1,7-2,9 % sur les vieux fichiers corrompus. Le filtre agit là où
  il y a de vraies pointes.
- Tests unitaires : une pointe isolée (40 dans une suite de 10) est remplacée ; un trou de 300 ms donne 31 points
  marqués ; un saut de timestamp en arrière coupe bien en deux segments.

### Points ouverts

- **Pas de normalisation** de l'amplitude (le loader Wallhack n'en fait pas). Mais l'échelle varie selon les
  enregistrements (valeurs brutes jusqu'à ±115 dans `demo_*`, ±50 dans `nlos_*`), probablement à cause du gain
  automatique du récepteur. Risque : le modèle apprend le gain plutôt que l'activité. À regarder à l'étape 4
  (vérifier ce que fait le paper avant de décider).
- Ordre des sous-porteuses de Wallhack : en attente du CSV du binôme.

---

## Étape 4 : entraînement (`train.py`, 01/12/2026)

torch 2.15.0 et torchvision 0.29.2, en version **CPU** dans `.venv` (ce PC n'a pas de GPU ; 8 cœurs, 15 Go de RAM).

### Recette (celle du paper, décision D)

- EfficientNetV2-S torchvision, `weights=None`, 1re convolution à 1 canal, sortie à 3 classes : **même
  architecture** que `trainEfficientNetV2-small.py` (Phase 1). Vérifié : le `best_model.pth` de la Phase 1 se
  charge sans erreur dans `build_model()`.
- Adam lr 1e-4, batch 16, 400 epochs, 10 runs (graine = numéro du run), perte d'entropie croisée.
- **Échantillonneur équilibré** : `WeightedRandomSampler`, poids 1/effectif de la classe, tirage avec remise.
- **Rotation circulaire en temps** : décalage aléatoire de 0 à 400 points (`np.roll` sur l'axe du temps),
  entraînement seulement.
- **Meilleur modèle de chaque run** = meilleure précision de validation ; `best_model.pt` = meilleur des runs.

### Découpage par session

- Par scénario : dernière session = **test**, avant-dernière = **validation**, les autres = **entraînement**.
  Avec 4 sessions : 1-2 entraînement, 3 validation, 4 test. Modifiable avec `--split`.
- Une session entière va dans un seul ensemble : **aucune fenêtre ne chevauche deux ensembles**.
- Fenêtres d'entraînement : toutes au pas de 1. Validation et test : **pas de 100 points (1 s)**, pour ne pas
  gonfler artificiellement le nombre de fenêtres presque identiques.

### Adaptation : définition d'une epoch

- Une epoch = `--samples-per-epoch` tirages de l'échantillonneur. Par défaut = nombre de fenêtres
  d'entraînement au pas de 1 (ce que fait un `WeightedRandomSampler` avec `num_samples = len(dataset)`).
- **Temps mesuré sur ce PC : 1,94 s par batch de 16.** Avec le plan de collecte (2 sessions d'entraînement × 2
  scénarios × 3 classes × 60 s ≈ 67 000 fenêtres au pas de 1), une epoch par défaut prendrait environ 2 h 20 :
  400 epochs × 10 runs est **impossible sur ce PC**.
- Recette complète : sur un GPU (machine du binôme ?). Version réduite proposée sur ce PC :
  `--runs 3 --epochs 60 --samples-per-epoch 480` (≈ 1 min par epoch, ≈ 3 h au total). **À signaler comme un écart
  au paper** dans les résultats.

### Test de la chaîne (01/12, faux dataset)

Faux dataset fabriqué dans le scratchpad à partir des 7 anciens CSV (3 sessions par scénario ; `marchebras` = copie
de `marche`, faute d'enregistrement). `--quick` : 2 runs × 2 epochs, 24 s. Tout s'exécute, les fichiers sont
produits. Les chiffres obtenus n'ont **aucune valeur** (données factices, 2 epochs).

---

## Étape 5 : évaluation (`evaluate.py`, 01/12/2026)

- Pour chaque run, sur le test : accuracy, précision, rappel et F1 par classe et en macro, matrice de confusion ;
  tout le test, puis LOS et NLOS séparément. Moyenne ± écart-type sur les runs. `best_model.pt` rapporté à part.
- Sorties dans le dossier du run : `results.md`, `results.json`, `confusion_*.png`.
- **Inter-domaines** : `--external-model` évalue un modèle entraîné ailleurs sur mes données (par défaut toutes mes
  sessions, puisqu'il ne les a jamais vues). Testé avec `wallhack1.8k/best_model.pth` : il se charge et s'évalue.
- Raisons attendues d'une chute en inter-domaines (à confronter aux vrais chiffres) : autre pièce, autre
  matériel (antennes Biquad/PIFA de Wallhack contre cartes nues), autre gain et donc autre échelle d'amplitude
  (pas de normalisation), ordre des sous-porteuses et convention complexe différents dans le loader Wallhack
  (points A et B), débit différent (rééchantillonné à 100 Hz chez moi). Réglages exacts de ce modèle : point E.

---

## Étape 6 : démo en direct (`live_demo.py`, 01/12/2026)

- Lit le port série (ou rejoue un CSV avec `--replay`, `--fast` pour ne pas attendre), garde 5 s de paquets et,
  chaque seconde (`--step`), traite les 4 dernières secondes avec **la même chaîne que `build_dataset.py`**
  (amplitude, Hampel, 100 Hz, 401 points). Le tampon est vidé à chaque saut de `local_timestamp`.
- **Mode variance** : coefficient de variation (écart-type / moyenne) dans le temps de l'amplitude moyenne sur les
  52 sous-porteuses. Diviser par la moyenne rend la statistique peu sensible au gain du récepteur.
  Seuils calculés par `--calibrate` sur le dataset (seuil qui maximise la précision équilibrée) :
  t1 = rien / présence, t2 = marche / marche + bras. **t2 n'est gardé que si sa précision équilibrée atteint
  0,7** ; sinon la démo affiche seulement « rien / présence ».
- **Mode model** : le modèle de `train.py` prédit la classe ; affiche les 3 probabilités. `--smooth N` = vote
  majoritaire sur les N dernières décisions.
- Test par rejeu (01/12, seuil calculé sur le faux dataset, donc sur les mêmes enregistrements : optimiste) :
  CV « vide » 0,042-0,064, CV « marche » 0,09-0,44 en LOS **et** en NLOS ; t1 = 0,078 sépare tous les cas.
  Premier indice que la détection de présence par variance marche même à travers le mur, **à confirmer sur les
  vraies sessions** (seuil calculé sur les sessions d'entraînement, mesuré sur le test).

---

## Commandes, dans l'ordre

```
cd ~/esp/phase3
python3 collect.py --scenario los  --zone z1 --session 1 --participant P1    # ... sessions 1 à 4
python3 collect.py --scenario nlos --zone z1 --session 1 --participant P1    # ... sessions 1 à 4
.venv/bin/python build_dataset.py
.venv/bin/python train.py --runs 3 --epochs 60 --samples-per-epoch 480       # version CPU (écart au paper)
.venv/bin/python evaluate.py --run runs/<dossier> \
    --external-model ~/Bureau/Q1/MASTER/ESS/wallhack1.8k/best_model.pth
.venv/bin/python live_demo.py --calibrate
.venv/bin/python live_demo.py --mode variance
.venv/bin/python live_demo.py --mode model --model runs/<dossier>/best_model.pt --smooth 3
```

---

## Entraînement sur Colab (décision d'Amara, 01/12/2026)

- Les epochs seront calculées sur le **GPU de Colab**. Mode d'emploi : `COLAB.md`.
- Ajouté à `train.py` pour Colab : **reprise automatique** (point de reprise `runXX_last.pt` à chaque epoch,
  écriture atomique ; relancer la même commande reprend au bon run et à la bonne epoch), `--max-hours` (arrêt
  propre avant la coupure), `--start-run`. Refus de reprendre si un réglage diffère du run existant.
  Testé le 01/12 : 4 coupures forcées sur 2 runs × 2 epochs, reprise correcte à chaque fois.
- Même sur GPU, la recette complète avec une epoch = toutes les fenêtres au pas de 1 (≈ 67 000) demanderait des
  centaines d'heures. Il faudra fixer `--samples-per-epoch` après avoir mesuré la vitesse sur Colab, et le
  **signaler comme un écart au paper**. Valeur retenue : *à compléter*.

---

## Collecte : port série du récepteur (01/12/2026)

- Le récepteur était branché sur la prise **USB native** de l'ESP32-S3 (`usb-Espressif_USB_JTAG_serial_debug_unit_
  A4:CB:8F:D3:5A:B0`, `/dev/ttyACM1`) et non sur la prise UART (CH340, `usb-1a86_...`). Vérifié le 01/12 : cette
  prise envoie aussi les CSI (454 lignes `CSI_DATA` en 5 s ≈ 91/s). `collect.py` et `live_demo.py` prennent
  maintenant automatiquement la prise présente (UART d'abord, sinon USB native) et affichent le port utilisé.
- Un premier essai a échoué (`Input/output error`) : le dock USB-C a redémarré (journal du noyau, 15:57:56) et
  le récepteur a disparu. **Brancher le récepteur directement sur le PC.**
- Le firmware (`csi_recv`) écrit aussi des lignes de log entre les lignes CSI, par exemple
  `compensate_gain 0.316228, agc_gain 35, fft_gain 3`. Deux conséquences :
  1. Le **gain automatique (AGC) varie** (20 à 35 dans un seul essai de 5 s) et le firmware calcule un gain de
     compensation. Si cette compensation est appliquée aux CSI, l'échelle des amplitudes en dépend : à relier au
     point ouvert sur la normalisation. À vérifier dans la configuration du firmware.
  2. Ces lignes de log peuvent se coller aux lignes CSI et expliquer une partie des lignes corrompues des anciens
     fichiers ; elles sont de toute façon rejetées (JSON invalide ou taille ≠ 256).

---

## Session 1 LOS (01/12/2026) et problème de résolution des CSI

Session `los_z1_s01` : 3 × ≈ 5 440 lignes gardées, 0 rejet, 0 trou, 90,6-90,8 Hz, 14 fenêtres de 4 s par classe.
Statistique de variance (CV, fenêtres au pas de 1 s) : vide 0,055 / 0,061 / 0,068 (p10 / p50 / p90),
marche 0,213 / 0,313 / 0,383, marche + bras 0,212 / 0,291 / 0,340. **La présence se voit très nettement** ;
marche et marche + bras se recouvrent.

**Problème** : valeurs brutes de -27 à 25, 30 % de zéros, 90 % des valeurs entre -3 et 3 ; amplitude moyenne 2,5
(contre 17,4 dans `demo_vide` et 6,8 dans `nlos_vide`, à RSSI comparable : -53 contre -51 et -58).

**Cause** (lue dans `~/esp/esp-csi/examples/get-started/csi_recv/main/app_main.c`, firmware compilé le 07/11) :
`CONFIG_GAIN_CONTROL 1`, `CONFIG_FORCE_GAIN 0`. Le firmware mesure un gain de référence (AGC + FFT) sur les 100
premiers paquets après le démarrage, puis **multiplie chaque valeur CSI par `compensate_gain` et la tronque en
entier** : `(int16_t)(compensate_gain * info->buf[i])`. Quand le gain du récepteur monte au-dessus de la référence
(log : `compensate_gain 0.316228, agc_gain 35`), les valeurs sont divisées par ≈ 3 puis tronquées : on perd la
résolution, l'amplitude devient surtout du bruit de quantification. Le firmware écrit aussi une ligne de log
`ESP_LOGI` à **chaque paquet**, ce qui charge la liaison série et peut casser des lignes CSI.

### Décision (Amara, 01/12) : option 1, gain figé

Modification de `~/esp/esp-csi/examples/get-started/csi_recv/main/app_main.c` (firmware v2) :
- `CONFIG_FORCE_GAIN 1` : après les 100 premiers paquets, le gain AGC/FFT est **figé** à la référence mesurée ;
  la compensation reste ≈ 1, les valeurs CSI gardent leur pleine résolution int8 et l'échelle est stable pendant
  toute la session.
- Log `compensate_gain ...` de chaque paquet passé de `ESP_LOGI` à `ESP_LOGD` (n'est plus affiché).
- Log `fft_force ..., agc_force ...` passé de `ESP_LOGD` à `ESP_LOGI` : le gain figé s'affiche une fois au démarrage.
- Sauvegardes : `phase3/firmware/csi_recv_app_main.v1.c` (avant), `csi_recv_app_main.v2.c` (après),
  `csi_recv_v1_vs_upstream.diff` (mes modifications de Phase 2 par rapport à esp-csi : canal 6, HT20).
- Compilé le 01/12 à 16:19 avec ESP-IDF 5.4.2 (`source ~/.espressif/tools/activate_idf_v5.4.2.sh`) : OK.
- **Conséquence pour le protocole** : la référence de gain est mesurée au démarrage. **Redémarrer le récepteur
  (bouton RST) au début de chaque session, pièce vide et personne immobile**, puis attendre quelques secondes.
- La session 1 (firmware v1) n'est pas compatible avec les suivantes : à refaire.

### Firmware v2 flashé et vérifié (01/12)

Lecture de 6 s après le flash : 90,8 CSI/s, valeurs brutes -23 à 21, **3 % de zéros (contre 30 %)**, amplitude
moyenne **12,4 (contre 2,5)**, plus de log à chaque paquet. **Ouvrir le port série redémarre le récepteur**
(log de démarrage `esp_image` reçu) : la référence de gain est donc mesurée à chaque lancement de `collect.py`.
`collect.py` demande maintenant « pièce vide, tout le monde immobile » avant d'ouvrir le port, puis attend 5 s
(le bouton RST n'est plus nécessaire).

---

## Décision (Amara, 01/12) : classe « marche + bras » retirée du protocole

- Protocole à **2 classes** : 0 = vide, 1 = marche. Écart au paper (3 classes) **à signaler**.
- Raison : temps de collecte limité avant le 08/12, et marche / marche + bras se recouvraient dans la session 1
  (CV médian 0,313 contre 0,291).
- Scripts adaptés : `collect.py` (classes 0 et 1 par défaut), `train.py` (nombre de classes déduit des données,
  noté dans `config.json`), `evaluate.py` (matrices 2 × 2 ; le modèle Wallhack à 3 sorties est évalué en comptant
  ses prédictions « marche + bras » comme « marche »), `live_demo.py` (nombre de sorties lu dans le modèle).
  Chaîne retestée sur un faux dataset à 2 classes le 01/12 : OK.
- Session 1 (firmware v1, 3 classes) déplacée dans `data/rejet_firmware_v1/` avec son `sessions.csv` : à refaire.
- Nouveau plan : 4 sessions LOS + 4 sessions NLOS × 2 classes × 60 s → 56 fenêtres de 4 s par classe et par
  scénario, 112 par classe. Une session ≈ 3 min.

### Session 1 coupée en deux lancements (01/12) : rejetée

`los_z1_marche_s01` (16:28) et `los_z1_vide_s01` (16:30) ont été enregistrés dans **deux lancements** de
`collect.py`, donc deux démarrages du récepteur et deux gains de référence : amplitude moyenne **17,5 (vide)
contre 8,6 (marche)**, RSSI -45 contre -51. Un modèle pourrait apprendre l'échelle au lieu de l'activité.
Fichiers déplacés dans `data/rejet_session_coupee/`. `collect.py` refuse maintenant de compléter une session
déjà commencée (une session = un seul lancement).

**Conséquence à retenir** : le gain de référence change à chaque lancement, donc l'échelle des amplitudes
change **d'une session à l'autre**. Dans une session, les classes partagent la même échelle (et leur ordre est
tiré au hasard). Mais entre la session de test et celles d'entraînement, l'échelle peut différer : la question
de la **normalisation par fenêtre** (diviser chaque fenêtre par son amplitude moyenne) devient importante.
À décider avant l'entraînement.

### Sessions LOS 1 à 4 terminées (01/12)

56 fenêtres de 4 s par classe. Rejets : 1 ligne (session 2). Seule alerte : `los_z1_marche_s02`, 10 trous de 50 à
66 ms (sous le seuil de 100 ms : aucune fenêtre perdue), probablement le corps qui masque la ligne de vue.

| Session | vide : amplitude moy. | vide : CV médian | marche : amplitude moy. | marche : CV médian |
|---|---|---|---|---|
| 1 | 15,7 | 0,027 | 10,7 | 0,279 |
| 2 | 16,1 | 0,023 | 13,7 | 0,298 |
| 3 | 15,9 | 0,027 | 12,0 | 0,316 |
| 4 | 15,7 | 0,027 | 11,5 | 0,338 |

- **L'échelle « vide » est stable d'une session à l'autre (15,7-16,1, < 3 %)** : le gain de référence, mesuré pièce
  vide à chaque lancement, se reproduit bien. Le risque d'écart d'échelle entre sessions est donc faible en LOS.
- L'amplitude baisse quand quelqu'un marche (atténuation physique, cohérente avec le RSSI) : c'est un vrai indice.
  Normaliser chaque fenêtre par son amplitude moyenne supprimerait cet indice ; le CV, lui, ne dépend déjà pas de
  l'échelle. Décision sur la normalisation : après les sessions NLOS.

---

## Collecte terminée et dataset final (01/12/2026)

16 enregistrements (4 sessions × 2 classes × LOS/NLOS), 87 111 lignes, **0 rejet**, 0 discontinuité, Hampel
0,004-0,058 %. **112 fenêtres disjointes de 4 s par classe** (56 LOS + 56 NLOS), 22 396 fenêtres au pas de 1 par
enregistrement-type.

### Correction : le récepteur n'a PAS redémarré à chaque session

`local_timestamp` augmente sans interruption de 662 s (LOS s01, 16:34) à 2 037 s (NLOS s01, 16:57) puis continue
en négatif : le récepteur a démarré **une seule fois**, au flash (≈ 16:23), et ouvrir le port ne le redémarre pas.
La ligne `esp_image` vue le 01/12 était le démarrage qui suit le flash, pas un effet de l'ouverture du port.
- Conséquence positive : **un seul gain de référence pour toutes les sessions** (mesuré au démarrage, pièce vide).
  L'étape « PIÈCE VIDE » de `collect.py` était inutile, mais sans effet néfaste.
- Le diagnostic de la « session coupée » (deux gains de référence) était **faux** : l'écart 17,5 / 8,6 venait
  d'autre chose (même ordre que l'atténuation physique observée ensuite en LOS : 15,7 / 10,7). Le rejet de ces
  fichiers n'a rien coûté puisque la session a été refaite.
- **Pour une démo ou une nouvelle collecte** : le gain de référence est celui du dernier démarrage. Redémarrer le
  récepteur (RST) pièce vide si on change de pièce ou de disposition.

### Horodatage : compteur 32 bits affiché en signé

Le firmware affiche `rx_ctrl->timestamp` avec `%d` : passage de +2 147 s à -2 147 s au bout de 35,8 min (entre
NLOS s01 et s02 ; aucun enregistrement coupé). Corrigé dans `build_dataset.py` (`unwrap32`), `collect.py` et
`live_demo.py` : le compteur est ramené en non signé et ses tours sont recollés au lieu d'être traités comme des
discontinuités.

### Échelle d'amplitude par session (gain identique pour toutes)

| | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| LOS vide / marche | 15,7 / 10,7 | 16,1 / 13,7 | 15,9 / 12,0 | 15,7 / 11,5 |
| NLOS vide / marche | 14,4 / 14,1 | 14,3 / **8,9** | **9,6 / 9,3** | 9,3 / 9,1 |

En NLOS, l'amplitude chute d'environ 35 % entre `nlos s02 vide` (17:00) et `nlos s02 marche` (17:02), puis reste
basse. Le gain étant figé, c'est **le canal qui a changé** (carte ou émetteur déplacé, porte, objet, batterie ?) :
*cause à demander à Amara*. Dans le découpage par défaut, l'entraînement NLOS (s1-s2) mélange les deux échelles
et le test (s4) est à l'échelle basse.

### Référence par variance (seuil sur les sessions 1-3, test sur la session 4, jamais vue)

| | seuil CV | vide bien classées | marche bien classées | accuracy |
|---|---|---|---|---|
| LOS | 0,117 | 56/56 | 56/56 | 1,000 |
| NLOS | 0,099 | 56/56 | 56/56 | 1,000 |
| LOS + NLOS | 0,099 | 112/112 | 112/112 | 1,000 |

Fenêtres au pas de 1 s (elles se chevauchent à 75 %). Limites : une seule personne, une pièce, un après-midi.
Démo calibrée sur tout le dataset (`thresholds.json`, t1 = 0,099) ; rejeu des 4 enregistrements de la session 4 :
55/55 décisions correctes pour chacun.

### Inter-domaines : modèle Wallhack (Phase 1) sur mes données

Sur toutes mes fenêtres (pas de 1 s, ses prédictions « marche + bras » comptées « marche ») : **LOS 99,8 %**
(vide 224/224, marche 223/224), **NLOS 52,0 %** (208 vides sur 224 prédites « marche »).
**Test de sensibilité à l'échelle** (session 4, fenêtres multipliées par un facteur) : LOS vide prédit « marche »
à 0 % tel quel, mais à 86 % pour ×0,7 et 93 % pour ×1,4 ; NLOS vide : 100 % tel quel, 18 % pour ×1,4, 0 % pour
×2. **Le modèle Wallhack décide surtout sur l'amplitude absolue** : son 99,8 % en LOS est une coïncidence
d'échelle, pas une généralisation. Explication de la chute inter-domaines : autre matériel et autre gain donc
autre échelle, que ce modèle (entraîné sans normalisation) ne supporte pas.

### Décision : normalisation par fenêtre (`--norm window`, défaut de `train.py`)

Chaque fenêtre est divisée par son amplitude moyenne (temps × 52 sous-porteuses). Raisons : (1) l'échelle change
en NLOS en cours de collecte (tableau ci-dessus) ; (2) le test de sensibilité montre qu'un modèle sans
normalisation apprend l'échelle ; (3) en NLOS l'amplitude moyenne ne distingue presque pas les classes, seule la
variation compte. On perd l'indice d'atténuation en LOS. `--norm none` reste disponible pour comparer
(expérience utile pour la défense). `evaluate.py` et `live_demo.py` appliquent la normalisation du run
(lue dans `config.json`) ; le modèle externe est évalué sans normalisation.

---

## Changement de salle : reprise de la collecte (04/12/2026)

Décision d'Amara et du binôme : nouvelle salle, collecte refaite de zéro. **Supprimés le 04/12** : `data/`
(CSV, `raw/`, `rejet_*`, `sessions.csv`), `dataset/`, `ess_colab/`, `ess_colab.zip`, `thresholds.json`.
Les chiffres des sections du 01/12 ci-dessus concernent l'**ancienne salle (z1)** : ils restent comme historique
mais ne sont plus reproductibles. Firmware v2, protocole et traitement inchangés. Nouvelle zone : `z2`.
- Décision (04/12) : **LOS uniquement pour l'instant** (pas de mur). NLOS éventuellement plus tard, mêmes
  emplacements de cartes. Les scripts déduisent les scénarios des données : un dataset LOS seul fonctionne.

### Collecte LOS z2 du 04/12 (16:06-16:21) : qualité dégradée

| | 01/12 (z1) | 04/12 (z2) |
|---|---|---|
| Débit reçu | 90,1-90,9 paquets/s | 70,8-82,6 paquets/s |
| Lignes série rejetées (champs/JSON/taille) | 0-1 | 70-150 par enregistrement |
| Trous > 50 ms | 0-10 | 74-163 (plus nombreux pièce **vide**) |
| Hampel | 0,004-0,058 % | 0,17-0,40 % |
| Fenêtres disjointes de 4 s par enregistrement | 14 | 6-13 (34 vide, 41 marche au total) |

- Amplitude 60-71 (vide) contre 15,7 en z1 : nouveau gain de référence (RST dans la nouvelle salle), sans effet
  avec `--norm window`. RSSI -41/-42 vide, -42 à -50 marche.
- Les trous existent pièce vide : ce n'est pas le corps. Scan Wi-Fi du PC à 16:2x : **3 réseaux sur le canal 9
  (signal 49)**, qui recouvre le canal 6 utilisé par les cartes. Hypothèse : interférence de canal adjacent.
- Les lignes série corrompues sont un autre problème (côté USB/PC), absent le 01/12.
- **Correction (04/12, ~16:45)** : les deux firmwares passent au **canal 1** (plus de recouvrement avec le canal 9,
  20 MHz donc pas de canal secondaire). Sauvegardes canal 6 : `firmware/csi_send_app_main.canal6.c` et
  `firmware/csi_recv_app_main.v2_canal6.c`. Build de l'émetteur périmé (7/11) : `idf.py fullclean` nécessaire.
  Récepteur reflashé. Données canal 6 rangées dans `data/rejet_canal6/` (gardées pour le rapport), `dataset/` supprimé.
- Émetteur (MAC a4:cb:8f:d3:58:18, port UART 1a86) reflashé au canal 1 le 04/12.

### Vraie cause : pertes sur la liaison série côté PC (04/12, ~17:00)

**Le diagnostic « interférence canal 9 » était faux.** Le compteur `id` du récepteur (incrémenté à chaque CSI reçu)
montre que la carte recevait **90,9 paquets/s dans tous les enregistrements du 04/12** : les trous venaient tous
d'`id` sautés, donc de lignes perdues entre la carte et le PC (0 trou avec `id` consécutifs = 0 perte radio).
- Lignes de ~900 o à 90,9 Hz = 82 ko/s. `pyserial.readline()` lit octet par octet : le tampon du noyau déborde,
  lignes perdues ou coupées (d'où aussi les rejets champs/JSON/taille et le plantage `csv.Error`).
- Test : 2 Mbauds + `readline()` = pire (483 perdues en 15 s) ; 2 Mbauds + lecture par blocs = 0 rejet, 0 trou.
- Hypothèse pour le 01/12 (0 perte) : amplitude ~4× plus faible (16 contre 70), donc lignes plus courtes.
- **Corrections** : `collect.py` (`SerialSource.readline` par blocs ; une ligne illisible compte comme rejet
  « champs » au lieu de planter), utilisé aussi par `live_demo.py`. Console UART du récepteur à **2 000 000
  bauds** (`BAUD` de `collect.py` aussi ; sauvegarde `firmware/csi_recv_sdkconfig.921600`) : moins de temps
  passé à imprimer dans le callback CSI (4,5 ms par ligne au lieu de 9,8 ms).
- Canal 1 gardé (sans effet démontré, sans inconvénient). Récepteur branché sur sa prise UART (CH343, 1a86).
- Vérification 20 s avec `collect.record` : 90,9 Hz, 0 rejet, 0 trou > 50 ms.
- Les 8 enregistrements du 04/12 16:06-16:21 sont dans `data/rejet_perte_serie/` (gardés pour le rapport).

## Collecte LOS z2 (04/12, 16:51-17:04) : dataset final de la nouvelle salle

Firmware canal 1, UART 2 Mbauds, `collect.py` à lecture par blocs, RST pièce vide avant la session 1.
8 enregistrements, 0 rejet, 90,6-90,9 Hz, 1 seul trou > 50 ms (51,6 ms), Hampel 0,002-0,07 %.
**56 fenêtres disjointes de 4 s par classe** (LOS seule).

| Session | vide : amplitude / CV médian | marche : amplitude / CV médian |
|---|---|---|
| 1 | 20,2 / 0,029 | 7,4 / 0,394 |
| 2 | 17,4 / 0,034 | 11,4 / 0,366 |
| 3 | 14,5 / 0,073 | 9,4 / 0,347 |
| 4 | 10,7 / 0,061 | 9,9 / 0,376 |

- **Dérive « vide »** : amplitude 20,2 → 10,7 en 12 min, RSSI -43 → -49 dB (même ordre : environ -5,5 dB), bruit
  -98 stable. Gain figé, donc **le canal s'est atténué** : cause à demander à Amara (objet, porte, personne
  proche, alimentation de l'émetteur ?). Le CV « vide » monte aussi en s3-s4. Sans effet sur le modèle avec
  `--norm window`, mais à signaler.
- **Référence par variance** (seuil sur s1-3, test sur s4 jamais vue, pas de 1 s) : seuil 0,161 ;
  vide 55/56, marche 56/56 (accuracy 0,991). Les classes se recouvrent un peu (CV vide max 0,180, CV marche
  min 0,087) : ce n'est plus 100 % comme en z1.
- Démo : `thresholds.json` recalculé sur tout le dataset z2, t1 = 0,161 (précision équilibrée 0,993). Rejeu de
  la session 4 : 55/55 « rien » sur vide, 55/55 « présence » sur marche.
- `ess_colab.zip` refait (dataset z2 + `train.py` + `evaluate.py`) pour le binôme.
- Démo en direct testée par Amara le 04/12 en fin d'après-midi (`live_demo.py --mode variance --smooth 3`, seuil z2 0,161) : présence bien détectée.
