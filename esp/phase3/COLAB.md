# Entraîner sur Colab (GPU)

## 1. Sur ton PC : préparer l'archive

Après la collecte et `build_dataset.py` :

```
cd ~/esp/phase3
zip -r ess_colab.zip dataset train.py evaluate.py
```

Dépose `ess_colab.zip` dans Google Drive, dans un dossier `ess/`. Pour le test inter-domaines, dépose aussi
`~/Bureau/Q1/MASTER/ESS/wallhack1.8k/best_model.pth` dans `ess/`, sous le nom `best_model_phase1.pth`.

Les CSI des participants partent sur Google Drive : vérifie que leur accord couvre ce stockage.

## 2. Dans Colab : une cellule par bloc

Menu *Exécution > Modifier le type d'exécution > GPU* d'abord.

```python
from google.colab import drive
drive.mount('/content/drive')
```

```
!mkdir -p /content/ess && cd /content/ess && unzip -q -o /content/drive/MyDrive/ess/ess_colab.zip
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

Les données sont copiées sur le disque local de Colab (lecture rapide) ; les résultats vont sur Drive (ils
survivent aux coupures).

## 3. Mesurer la vitesse avant de choisir les réglages

```
!cd /content/ess && python train.py --quick --out /content/test_quick
```

Note la durée d'une epoch (64 tirages = 4 batches) et déduis le temps par batch `t`.
Durée totale ≈ `t × (samples_per_epoch / 16) × epochs × runs`.

Par défaut, `samples_per_epoch` = nombre de fenêtres d'entraînement au pas de 1 (≈ 67 000 avec le plan de collecte,
le script l'affiche au démarrage) : 4 200 batches par epoch. Même à 0,1 s par batch, une epoch prendrait 7 min et
la recette complète (400 epochs × 10 runs) environ 470 h. **Il faudra réduire `--samples-per-epoch`** et le noter
comme un écart au paper. Exemple : pour tenir en 12 h avec 400 epochs × 10 runs à 0,1 s par batch,
`--samples-per-epoch 1600` (100 batches par epoch).

## 4. Lancer l'entraînement (reprise automatique)

```
!cd /content/ess && python train.py --out /content/drive/MyDrive/ess/runs/paper \
    --samples-per-epoch 1600 --max-hours 3.5 --workers 2
```

- `--max-hours 3.5` : le script s'arrête proprement avant la coupure de Colab et sauve un point de reprise.
- Après une coupure (ou le lendemain) : remonte Drive, refais l'étape 2, puis **relance exactement la même
  commande**. Les runs terminés sont passés, le run en cours repart de sa dernière epoch.
- Si un réglage diffère du run existant, le script refuse de reprendre (pour ne pas mélanger deux expériences).

## 5. Évaluer

```
!cd /content/ess && python evaluate.py --run /content/drive/MyDrive/ess/runs/paper \
    --external-model /content/drive/MyDrive/ess/best_model_phase1.pth
```

Résultats dans `MyDrive/ess/runs/paper/` : `results.md`, `results.json`, `confusion_*.png`, `best_model.pt`.
Rapatrie ce dossier dans `~/esp/phase3/runs/` pour la démo en direct
(`live_demo.py --mode model --model runs/paper/best_model.pt`).
