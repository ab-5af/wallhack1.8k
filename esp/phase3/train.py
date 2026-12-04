#!/usr/bin/env python3
"""Étape 4 : entraînement EfficientNetV2-S sur le dataset de build_dataset.py (recette du paper).

Recette par défaut : EfficientNetV2-S torchvision sans poids pré-entraînés (1 canal, 3 classes), Adam lr 1e-4,
batch 16, 400 epochs, échantillonneur équilibré (tirage avec remise, poids 1/effectif de la classe), rotation
circulaire aléatoire en temps (augmentation, entraînement seulement), 10 runs, meilleur modèle de chaque run
choisi sur la précision de validation.

Découpage PAR SESSION, scénario par scénario : par défaut, la dernière session = test, l'avant-dernière =
validation, les autres = entraînement. Une session entière va dans un seul ensemble : aucune fenêtre ne
chevauche deux ensembles.

Fenêtres : entraînement = toutes les fenêtres valides au pas de 1 (tirées par l'échantillonneur) ;
validation et test = pas de --eval-stride points (100 = 1 s par défaut, pour limiter la redondance).
Une « epoch » = --samples-per-epoch tirages (défaut : nombre de fenêtres d'entraînement au pas de 1).

Exemples :
  python train.py                                   # recette du paper (GPU conseillé)
  python train.py --runs 3 --epochs 100 --samples-per-epoch 480   # version réduite pour CPU
  python train.py --quick                           # test de la chaîne en quelques minutes
  python train.py --out /content/drive/MyDrive/ess/runs/paper --max-hours 3.5   # Colab, reprise automatique

Reprise : relancer la même commande avec le même --out. Les runs terminés sont passés, le run en cours
repart de son dernier point de reprise (runXX_last.pt). La reprise n'est pas identique au bit près si
--workers > 0 (tirages des rotations dans les processus de chargement).
"""
import argparse, json, os, random, shutil, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

WS = 401
CLASS_NAMES = ["vide", "marche", "marchebras"]
HERE = os.path.dirname(os.path.abspath(__file__))


def build_model(n_classes=3):
    """Même architecture que trainEfficientNetV2-small.py (Phase 1) : entrée 1 canal, n_classes en sortie."""
    m = models.efficientnet_v2_s(weights=None)
    c = m.features[0][0]
    m.features[0][0] = nn.Conv2d(1, c.out_channels, kernel_size=c.kernel_size, stride=c.stride,
                                 padding=c.padding, bias=False)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
    return m


def load_recordings(dataset_dir):
    man = pd.read_csv(os.path.join(dataset_dir, "manifest.csv"))
    recs = []
    for _, r in man.iterrows():
        z = np.load(os.path.join(dataset_dir, r["fichier"] + ".npz"))
        recs.append({"name": r["fichier"], "scenario": r["scenario"], "session": int(r["session"]),
                     "label": int(z["label"]), "amp": z["amp"], "starts": z["starts"]})
    return recs


def default_split(recs):
    """Par scénario : dernière session = test, avant-dernière = validation, le reste = entraînement."""
    split = {}
    for sc in sorted({r["scenario"] for r in recs}):
        sess = sorted({r["session"] for r in recs if r["scenario"] == sc})
        if len(sess) < 3:
            raise SystemExit(f"Scénario {sc} : {len(sess)} session(s), il en faut au moins 3 "
                             "(entraînement, validation, test).")
        split[sc] = {"train": sess[:-2], "val": [sess[-2]], "test": [sess[-1]]}
    return split


def parse_split(text):
    """Format : 'los:train=1,2;val=3;test=4|nlos:train=1,2;val=3;test=4'."""
    split = {}
    for block in text.split("|"):
        sc, rest = block.split(":")
        split[sc] = {}
        for part in rest.split(";"):
            k, v = part.split("=")
            split[sc][k] = [int(x) for x in v.split(",")]
    return split


def windows(recs, split, subset, stride):
    """Liste de (indice d'enregistrement, début de fenêtre, classe)."""
    out = []
    for i, r in enumerate(recs):
        if r["session"] not in split.get(r["scenario"], {}).get(subset, []):
            continue
        last = -10**9
        for s in r["starts"]:
            if s - last >= stride:
                out.append((i, int(s), r["label"]))
                last = s
    return out


def normalize(x, norm):
    """norm = 'window' : divise la fenêtre par son amplitude moyenne (sur le temps et les 52 sous-porteuses).
    Retire l'échelle globale (gain du récepteur, qui change d'une session à l'autre) et garde la forme du
    spectre et les variations dans le temps. norm = 'none' : amplitude brute (comme le loader Wallhack)."""
    if norm == "window":
        return x / max(float(x.mean()), 1e-6)
    return x


class WindowDataset(Dataset):
    def __init__(self, recs, items, rotate=False, norm="none"):
        self.recs, self.items, self.rotate, self.norm = recs, items, rotate, norm

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, s, c = self.items[k]
        x = normalize(self.recs[i]["amp"][s:s + WS].T, self.norm)   # [52, 401]
        if self.rotate:                                 # rotation circulaire en temps
            x = np.roll(x, random.randrange(WS), axis=1)
        return torch.from_numpy(np.ascontiguousarray(x)[None]).float(), c


def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(device)).argmax(1).cpu())
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=os.path.join(HERE, "dataset"))
    p.add_argument("--out", default=None, help="dossier du run (défaut : runs/<date>)")
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--samples-per-epoch", type=int, default=0, help="0 = nombre de fenêtres d'entraînement")
    p.add_argument("--eval-stride", type=int, default=100)
    p.add_argument("--split", default="", help="découpage manuel, voir parse_split")
    p.add_argument("--no-rotate", action="store_true")
    p.add_argument("--norm", choices=["none", "window"], default="window",
                   help="window : chaque fenêtre divisée par son amplitude moyenne (défaut, décision du 01/12)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--start-run", type=int, default=0, help="premier run à faire (pour répartir les runs)")
    p.add_argument("--max-hours", type=float, default=0,
                   help="s'arrête proprement après N heures (avant la coupure de Colab) ; 0 = jamais")
    p.add_argument("--ckpt-every", type=int, default=1, help="point de reprise toutes les N epochs")
    p.add_argument("--quick", action="store_true", help="2 runs x 2 epochs x 64 tirages : test de la chaîne")
    a = p.parse_args()
    if a.quick:
        a.runs, a.epochs, a.samples_per_epoch = 2, 2, 64
    if a.threads:
        torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    recs = load_recordings(a.dataset)
    split = parse_split(a.split) if a.split else default_split(recs)
    tr = windows(recs, split, "train", 1)
    va = windows(recs, split, "val", a.eval_stride)
    te = windows(recs, split, "test", a.eval_stride)
    if not tr or not va:
        raise SystemExit("Ensemble d'entraînement ou de validation vide.")
    n_classes = max(r["label"] for r in recs) + 1        # 2 avec le protocole du 01/12 (vide, marche)
    counts = np.bincount([c for _, _, c in tr], minlength=n_classes)
    if (counts == 0).any():
        raise SystemExit(f"Une classe est absente de l'entraînement : {dict(zip(CLASS_NAMES, counts))}")
    spe = a.samples_per_epoch or len(tr)
    out = a.out or os.path.join(HERE, "runs", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out, exist_ok=True)
    config = {**vars(a), "out": out, "device": device, "split": split, "samples_per_epoch": spe,
              "n_train_windows": len(tr), "n_val_windows": len(va), "n_test_windows": len(te),
              "train_class_counts": counts.tolist(), "n_classes": n_classes}
    cfg_path = os.path.join(out, "config.json")
    if os.path.exists(cfg_path):                         # reprise : les réglages doivent être identiques
        old = json.load(open(cfg_path))
        for k in ["epochs", "runs", "bs", "lr", "samples_per_epoch", "eval_stride", "no_rotate", "split",
                  "n_train_windows", "n_classes", "norm"]:
            if json.dumps(old.get(k)) != json.dumps(config.get(k)):
                raise SystemExit(f"Reprise impossible : '{k}' diffère du run existant ({old.get(k)} contre "
                                 f"{config.get(k)}). Change --out ou remets les mêmes réglages.")
    else:
        json.dump(config, open(cfg_path, "w"), indent=2)
    print(f"Appareil : {device} | découpage : {split}")
    print(f"Fenêtres : entraînement {len(tr)} (pas 1, par classe {counts.tolist()}), "
          f"validation {len(va)}, test {len(te)} (pas {a.eval_stride}) | {spe} tirages par epoch")

    weights = [1.0 / counts[c] for _, _, c in tr]
    val_loader = DataLoader(WindowDataset(recs, va, norm=a.norm), batch_size=64, num_workers=a.workers)
    sum_path = os.path.join(out, "summary.json")
    summary = json.load(open(sum_path)) if os.path.exists(sum_path) else []
    done = {s["run"] for s in summary}
    t_start = time.time()
    for run in range(a.start_run, a.runs):
        if run in done:
            print(f"run {run + 1}/{a.runs} déjà terminé : passé")
            continue
        seed = run
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        sampler = WeightedRandomSampler(weights, num_samples=spe, replacement=True, generator=gen)
        train_loader = DataLoader(WindowDataset(recs, tr, rotate=not a.no_rotate, norm=a.norm), batch_size=a.bs,
                                  sampler=sampler, num_workers=a.workers, drop_last=True)
        model = build_model(n_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        crit = nn.CrossEntropyLoss()
        best, best_ep, hist, ep0 = -1.0, -1, [], 0
        ckpt = os.path.join(out, f"run{run:02d}_last.pt")
        if os.path.exists(ckpt):                         # reprise après une coupure (Colab)
            st = torch.load(ckpt, map_location=device, weights_only=False)
            model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
            best, best_ep, hist, ep0 = st["best"], st["best_ep"], st["hist"], st["epoch"]
            random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"])
            torch.set_rng_state(st["torch_rng"]); gen.set_state(st["gen"])
            print(f"run {run + 1}/{a.runs} : reprise à l'epoch {ep0 + 1} (meilleure val {best:.4f})")
        for ep in range(ep0, a.epochs):
            model.train()
            t0, loss_sum, n = time.time(), 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(y)
                n += len(y)
            yv, pv = predict(model, val_loader, device)
            acc = float((yv == pv).mean())
            hist.append({"epoch": ep + 1, "loss": loss_sum / max(n, 1), "val_acc": acc,
                         "duree_s": round(time.time() - t0, 1)})
            if acc > best:
                best, best_ep = acc, ep + 1
                torch.save(model.state_dict(), os.path.join(out, f"run{run:02d}_best.pt"))
            left = (a.epochs - ep - 1) * hist[-1]["duree_s"] / 3600
            print(f"run {run + 1}/{a.runs} epoch {ep + 1}/{a.epochs} loss {hist[-1]['loss']:.4f} "
                  f"val {acc:.4f} (meilleure {best:.4f} à l'epoch {best_ep}) {hist[-1]['duree_s']} s "
                  f"| reste du run ≈ {left:.1f} h", flush=True)
            stop = bool(a.max_hours) and (time.time() - t_start) / 3600 >= a.max_hours and ep + 1 < a.epochs
            if (ep + 1) % a.ckpt_every == 0 or stop or ep + 1 == a.epochs:
                tmp = ckpt + ".tmp"
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1,
                            "best": best, "best_ep": best_ep, "hist": hist, "py_rng": random.getstate(),
                            "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                            "gen": gen.get_state()}, tmp)
                os.replace(tmp, ckpt)                    # écriture atomique : pas de fichier à moitié écrit
            if stop:
                raise SystemExit(f"--max-hours atteint : état sauvé dans {ckpt}. Relance la même commande "
                                 "pour reprendre.")
        pd.DataFrame(hist).to_csv(os.path.join(out, f"run{run:02d}_history.csv"), index=False)
        summary.append({"run": run, "seed": seed, "best_val_acc": best, "best_epoch": best_ep})
        json.dump(summary, open(sum_path, "w"), indent=2)
        os.remove(ckpt)                                  # run fini : le point de reprise ne sert plus
        if a.max_hours and (time.time() - t_start) / 3600 >= a.max_hours and run + 1 < a.runs:
            raise SystemExit(f"--max-hours atteint après le run {run + 1}. Relance la même commande pour la suite.")

    if len(summary) < a.runs:
        print(f"\n{len(summary)}/{a.runs} runs terminés. Relance avec le même --out pour les suivants.")
        return
    bestrun = max(summary, key=lambda s: s["best_val_acc"])
    shutil.copy(os.path.join(out, f"run{bestrun['run']:02d}_best.pt"), os.path.join(out, "best_model.pt"))
    print(f"\nMeilleur modèle (validation) : run {bestrun['run']} ({bestrun['best_val_acc']:.4f}) "
          f"-> {out}/best_model.pt\nÉvaluation : python evaluate.py --run {out}")


if __name__ == "__main__":
    main()
