#!/usr/bin/env python3
"""Étape 5 : évaluation des modèles de train.py sur l'ensemble de test (sessions jamais vues).

Pour chaque run : précision (accuracy), précision/rappel/F1 par classe et macro, matrice de confusion,
sur tout le test puis séparément LOS et NLOS. Puis moyenne ± écart-type sur les runs.
Le modèle « best_model.pt » (meilleur en validation) est aussi rapporté seul.

Option inter-domaines : --external-model <state_dict> évalue un modèle entraîné ailleurs (par ex. le
best_model.pth de la Phase 1, entraîné sur Wallhack1.8k) sur MES données. Par défaut sur toutes mes sessions
(ce modèle ne les a jamais vues) ; --external-subset test pour se limiter au test.

Sorties dans le dossier du run : results.json, results.md, confusion_*.png

  python evaluate.py --run runs/20261201-160000
  python evaluate.py --run runs/... --external-model ../../Bureau/Q1/MASTER/ESS/wallhack1.8k/best_model.pth
"""
import argparse, glob, json, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from train import (build_model, load_recordings, windows, WindowDataset, predict, CLASS_NAMES, HERE)


def metrics(y, p, n=3):
    cm = np.zeros((n, n), dtype=int)
    for t, q in zip(y, p):
        cm[t, q] += 1
    prec = np.array([cm[i, i] / cm[:, i].sum() if cm[:, i].sum() else 0.0 for i in range(n)])
    rec = np.array([cm[i, i] / cm[i, :].sum() if cm[i, :].sum() else 0.0 for i in range(n)])
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.where(prec + rec > 0, prec + rec, 1), 0.0)
    present = cm.sum(1) > 0                       # macro sur les classes présentes dans les vraies étiquettes
    return {"n": int(len(y)), "accuracy": float((y == p).mean()) if len(y) else float("nan"),
            "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
            "macro_precision": float(prec[present].mean()), "macro_recall": float(rec[present].mean()),
            "macro_f1": float(f1[present].mean()), "confusion": cm.tolist()}


def evaluate_model(state_path, recs, items, device, n_classes, norm="none", bs=64):
    """Le nombre de sorties du modèle est lu dans le state_dict. Si le modèle a plus de sorties que mes
    données n'ont de classes (modèle Wallhack à 3 classes, mes données à 2), ses prédictions « marche + bras »
    (classe 2) sont comptées comme « marche » (classe 1) : les deux signifient une personne qui marche."""
    state = torch.load(state_path, map_location=device, weights_only=True)
    n_out = state["classifier.1.weight"].shape[0]
    model = build_model(n_out).to(device)
    model.load_state_dict(state)
    loader = DataLoader(WindowDataset(recs, items, norm=norm), batch_size=bs)
    y, p = predict(model, loader, device)
    if n_out > n_classes:
        p = np.where(p >= n_classes, 1, p)
    scen = np.array([recs[i]["scenario"] for i, _, _ in items])
    out = {"tout": metrics(y, p, n_classes), "sorties_modele": int(n_out)}
    for sc in sorted(set(scen)):
        m = scen == sc
        out[sc] = metrics(y[m], p[m], n_classes)
    return out


def plot_cm(cm, title, path):
    n = len(cm)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cm[i, j]}\n{100 * norm[i, j]:.0f} %", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks(range(n), CLASS_NAMES[:n])
    ax.set_yticks(range(n), CLASS_NAMES[:n])
    ax.set_xlabel("prédit")
    ax.set_ylabel("vrai")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mean_std(results, part, key):
    vals = [r[part][key] for r in results if part in r and not np.isnan(r[part][key])]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (float("nan"),) * 2 + (0,)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="dossier produit par train.py")
    p.add_argument("--dataset", default=None, help="défaut : celui de config.json")
    p.add_argument("--external-model", default=None)
    p.add_argument("--external-subset", default="all", choices=["all", "test"])
    a = p.parse_args()
    cfg = json.load(open(os.path.join(a.run, "config.json")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    recs = load_recordings(a.dataset or cfg["dataset"])
    split = cfg["split"]
    n_classes = cfg.get("n_classes", 3)
    norm = cfg.get("norm", "none")
    te = windows(recs, split, "test", cfg["eval_stride"])
    if not te:
        raise SystemExit("Ensemble de test vide.")

    runs = sorted(glob.glob(os.path.join(a.run, "run*_best.pt")))
    per_run = []
    for path in runs:
        r = evaluate_model(path, recs, te, device, n_classes, norm)
        r["fichier"] = os.path.basename(path)
        per_run.append(r)
        print(f"{r['fichier']} : accuracy {r['tout']['accuracy']:.4f}, macro-F1 {r['tout']['macro_f1']:.4f}")
    best = evaluate_model(os.path.join(a.run, "best_model.pt"), recs, te, device, n_classes, norm)
    parts = ["tout"] + sorted({r["scenario"] for r in recs})
    agg = {part: {k: mean_std(per_run, part, k) for k in ["accuracy", "macro_precision", "macro_recall",
                                                          "macro_f1"]} for part in parts}
    cm_sum = np.sum([r["tout"]["confusion"] for r in per_run], axis=0).tolist()
    res = {"runs": per_run, "moyenne_ecart_type": agg, "best_model": best, "confusion_somme_runs": cm_sum}

    md = [f"# Résultats ({a.run})", "",
          f"Test : sessions {split} (partie test), {len(te)} fenêtres (pas {cfg['eval_stride']}), "
          f"{len(per_run)} runs, {cfg['epochs']} epochs, {cfg['samples_per_epoch']} tirages par epoch.", "",
          "| Partie | Accuracy | Macro-précision | Macro-rappel | Macro-F1 |", "|---|---|---|---|---|"]
    for part in parts:
        cells = [f"{m:.3f} ± {s:.3f}" for m, s, _ in (agg[part][k] for k in
                 ["accuracy", "macro_precision", "macro_recall", "macro_f1"])]
        md.append(f"| {part} | " + " | ".join(cells) + " |")
    md += ["", "Meilleur modèle en validation (best_model.pt), sur le test :", ""]
    for part in parts:
        if part in best:
            b = best[part]
            md.append(f"- {part} : accuracy {b['accuracy']:.3f}, macro-F1 {b['macro_f1']:.3f}, "
                      f"F1 par classe {dict(zip(CLASS_NAMES, [round(x, 3) for x in b['f1']]))}")
    plot_cm(cm_sum, "Test, somme des runs", os.path.join(a.run, "confusion_runs.png"))
    plot_cm(best["tout"]["confusion"], "Test, best_model.pt", os.path.join(a.run, "confusion_best.png"))
    for part in parts[1:]:
        if part in best:
            plot_cm(best[part]["confusion"], f"Test {part.upper()}, best_model.pt",
                    os.path.join(a.run, f"confusion_best_{part}.png"))

    if a.external_model:
        items = te if a.external_subset == "test" else (
            windows(recs, {sc: {"all": sorted({r['session'] for r in recs if r['scenario'] == sc})}
                           for sc in parts[1:]}, "all", cfg["eval_stride"]))
        ext = evaluate_model(a.external_model, recs, items, device, n_classes, "none")   # entraîné sans normalisation
        res["externe"] = {"modele": a.external_model, "sous_ensemble": a.external_subset, **ext}
        md += ["", f"## Inter-domaines : {a.external_model} ({a.external_subset}, {len(items)} fenêtres)", ""]
        if ext["sorties_modele"] > n_classes:
            md.append(f"Modèle à {ext['sorties_modele']} sorties, données à {n_classes} classes : ses prédictions "
                      "« marche + bras » sont comptées comme « marche ».")
        for part in parts:
            if part in ext:
                md.append(f"- {part} : accuracy {ext[part]['accuracy']:.3f}, macro-F1 {ext[part]['macro_f1']:.3f}")
        plot_cm(ext["tout"]["confusion"], "Inter-domaines (modèle externe)",
                os.path.join(a.run, "confusion_externe.png"))

    json.dump(res, open(os.path.join(a.run, "results.json"), "w"), indent=2)
    open(os.path.join(a.run, "results.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
