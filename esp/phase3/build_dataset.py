#!/usr/bin/env python3
"""Étape 3 : construit le dataset à partir des CSV de collect.py.

Pour chaque enregistrement :
  1. lecture et rejet des lignes invalides (JSON invalide, taille != 256, timestamp illisible), comptés ;
  2. amplitude des 52 sous-porteuses L-LTF dans l'ordre des fréquences : indices 38-63 (−26…−1) puis 1-26
     (+1…+26), amplitude = hypot(v[2k], v[2k+1]) ;
  3. découpage en segments aux sauts de local_timestamp (retour en arrière ou saut > 1 s) ;
  4. filtre de Hampel sur la suite des paquets bruts de chaque segment, par sous-porteuse ;
  5. rééchantillonnage linéaire à 100 Hz sur local_timestamp ;
  6. fenêtres de 401 points (≈ 4 s) : une fenêtre est valide si elle tient dans un segment et ne contient
     aucun trou entre paquets réels de plus de --max-gap-ms.

Sortie (--out, défaut dataset/) :
  <nom>.npz      : amp [T, 52] float32 (100 Hz), starts (débuts de fenêtres valides, pas de 1), label
  manifest.csv   : une ligne par enregistrement (scénario, zone, activité, session, classe, comptes)
  rapport.txt    : bilan (rejets, Hampel, fenêtres par classe et scénario)
Un modèle reçoit une fenêtre sous la forme [1, 52, 401] (sous-porteuses x temps), comme le loader Wallhack.
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd

SUB_IDX = list(range(38, 64)) + list(range(1, 27))   # ordre des fréquences : −26…−1, +1…+26
FS = 100.0
WS = 401
NAME_RE = re.compile(r"^(los|nlos)_([a-z0-9]+)_(vide|marche|marchebras)_s(\d+)$")


def parse_csv(path):
    df = pd.read_csv(path, dtype=str)
    rej = {"json": 0, "taille": 0, "timestamp": 0}
    amps, ts, labels = [], [], []
    for data, t, c in zip(df["data"], df["local_timestamp"], df["class"]):
        try:
            v = json.loads(data)
        except (ValueError, TypeError):
            rej["json"] += 1
            continue
        if not isinstance(v, list) or len(v) != 256:
            rej["taille"] += 1
            continue
        try:
            t = int(t)
        except (ValueError, TypeError):
            rej["timestamp"] += 1
            continue
        v = np.asarray(v, dtype=np.float32)
        amps.append(np.hypot(v[0::2], v[1::2])[SUB_IDX])
        ts.append(t)
        labels.append(int(c))
    if not amps:
        return None, None, None, rej, len(df)
    return np.stack(amps), unwrap32(ts), labels, rej, len(df)


def unwrap32(ts):
    """local_timestamp est un compteur 32 bits en µs que le firmware affiche en entier signé (%d) : il passe
    de +2 147 483 647 à -2 147 483 648 au bout de 35,8 min (vu le 01/12 entre nlos s01 et s02), puis revient à 0
    au bout de 71,6 min. On le ramène en non signé et on recolle les tours de compteur."""
    t = np.asarray(ts, dtype=np.int64) % (1 << 32)
    if len(t) < 2:
        return t
    dt = np.diff(t)
    dt[dt < -(1 << 31)] += 1 << 32
    return np.concatenate([[t[0]], t[0] + np.cumsum(dt)])


def split_segments(ts):
    """Indices de début/fin des segments à timestamps croissants sans saut > 1 s."""
    d = np.diff(ts)
    cut = np.where((d <= 0) | (d > 1_000_000))[0] + 1
    bounds = [0] + cut.tolist() + [len(ts)]
    return [(a, b) for a, b in zip(bounds, bounds[1:])]


def hampel(x, k, nsig, min_sigma=1.0):
    """Filtre de Hampel le long de l'axe 0 (temps), colonne par colonne.
    Un point est remplacé par la médiane de sa fenêtre [i-k, i+k] s'il s'en écarte de plus de
    nsig x max(1.4826 x MAD, min_sigma). min_sigma évite de traiter le bruit de quantification comme
    des valeurs aberrantes (amplitudes issues d'entiers int8 : MAD médian 0,3-0,7 mesuré le 01/12).
    Renvoie (x filtré, nombre de points remplacés)."""
    n = len(x)
    if n < 2 * k + 1:
        return x.copy(), 0
    pad = np.pad(x, ((k, k), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1, axis=0)   # [n, C, 2k+1]
    med = np.median(win, axis=2)
    sigma = np.maximum(1.4826 * np.median(np.abs(win - med[..., None]), axis=2), min_sigma)
    out = np.abs(x - med) > nsig * sigma
    y = x.copy()
    y[out] = med[out]
    return y, int(out.sum())


def resample(ts_us, amp):
    """Interpolation linéaire à FS Hz. Renvoie (grille en s, amp rééchantillonnée, trou max autour de chaque point)."""
    t = (ts_us - ts_us[0]) / 1e6
    grid = np.arange(0.0, t[-1] + 1e-9, 1.0 / FS)
    res = np.empty((len(grid), amp.shape[1]), dtype=np.float32)
    for c in range(amp.shape[1]):
        res[:, c] = np.interp(grid, t, amp[:, c])
    # pour chaque point de grille : taille du trou entre les deux paquets réels qui l'encadrent
    j = np.clip(np.searchsorted(t, grid, side="right"), 1, len(t) - 1)
    gap = t[j] - t[j - 1]
    return grid, res, gap


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset"))
    p.add_argument("--glob", default="*.csv")
    p.add_argument("--hampel-k", type=int, default=5, help="demi-fenêtre du filtre de Hampel, en paquets")
    p.add_argument("--hampel-nsig", type=float, default=3.0)
    p.add_argument("--hampel-min-sigma", type=float, default=1.0,
                   help="écart minimum (unités d'amplitude) : plancher contre le bruit de quantification")
    p.add_argument("--max-gap-ms", type=float, default=100.0, help="trou max toléré dans une fenêtre")
    p.add_argument("--loose", action="store_true",
                   help="accepte les noms hors convention (scénario/session 'inconnu') : pour tester")
    a = p.parse_args()

    files = sorted(glob.glob(os.path.join(a.data, a.glob)))
    files = [f for f in files if os.path.basename(f) != "sessions.csv"]
    if not files:
        sys.exit(f"Aucun CSV dans {a.data}")
    os.makedirs(a.out, exist_ok=True)
    rows, lines = [], []
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        m = NAME_RE.match(name)
        if m:
            sc, zone, act, sess = m.group(1), m.group(2), m.group(3), int(m.group(4))
        elif a.loose:
            sc, zone, act, sess = "inconnu", "inconnu", "inconnu", -1
        else:
            print(f"ignoré (nom hors convention) : {name}")
            continue
        amp, ts, labels, rej, n_lines = parse_csv(f)
        if amp is None:
            print(f"{name} : aucune ligne valide")
            continue
        if len(set(labels)) != 1:
            sys.exit(f"{name} : plusieurs classes dans un même fichier ({set(labels)})")
        label = labels[0]

        seg_amp, seg_starts, n_hampel, offset, n_disc = [], [], 0, 0, 0
        segs = split_segments(ts)
        n_disc = len(segs) - 1
        for s0, s1 in segs:
            if s1 - s0 < 2:
                continue
            filt, nh = hampel(amp[s0:s1], a.hampel_k, a.hampel_nsig, a.hampel_min_sigma)
            n_hampel += nh
            _, res, gap = resample(ts[s0:s1], filt)
            bad = gap > a.max_gap_ms / 1000.0
            # fenêtre [i, i+WS) valide si aucun point "mauvais" dedans
            cbad = np.concatenate([[0], np.cumsum(bad)])
            n_win = len(res) - WS + 1
            if n_win > 0:
                ok = (cbad[WS:WS + n_win] - cbad[:n_win]) == 0
                seg_starts.append(np.where(ok)[0] + offset)
            seg_amp.append(res)
            offset += len(res)
        full = np.concatenate(seg_amp) if seg_amp else np.zeros((0, 52), np.float32)
        starts = np.concatenate(seg_starts) if seg_starts else np.zeros(0, np.int64)
        np.savez_compressed(os.path.join(a.out, name + ".npz"), amp=full.astype(np.float32),
                            starts=starts.astype(np.int64), label=label)
        # fenêtres sans chevauchement (glouton) : pour vérifier l'objectif ≥ 100 par classe
        n_disjoint, nxt = 0, -1
        for s in starts:
            if s >= nxt:
                n_disjoint += 1
                nxt = s + WS
        n_valid = len(amp)
        rows.append({"fichier": name, "scenario": sc, "zone": zone, "activite": act, "session": sess,
                     "classe": label, "lignes": n_lines, "valides": n_valid, "rej_json": rej["json"],
                     "rej_taille": rej["taille"], "rej_timestamp": rej["timestamp"],
                     "discontinuites": n_disc, "hampel_remplaces": n_hampel,
                     "hampel_pct": round(100 * n_hampel / (n_valid * 52), 3),
                     "points_100hz": len(full), "fenetres_pas1": len(starts),
                     "fenetres_disjointes": n_disjoint})
        lines.append(f"{name}: {n_lines} lignes, {n_valid} valides, rejets {rej}, {n_disc} discontinuité(s), "
                     f"Hampel {rows[-1]['hampel_pct']} %, {len(starts)} fenêtres (pas 1), "
                     f"{n_disjoint} disjointes")

    man = pd.DataFrame(rows)
    man.to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    summary = man.groupby(["scenario", "activite"])[["fenetres_disjointes", "fenetres_pas1"]].sum()
    tot = man[["lignes", "valides", "rej_json", "rej_taille", "rej_timestamp", "hampel_remplaces"]].sum()
    report = ["Paramètres : sous-porteuses 38-63 puis 1-26, Hampel k=%d nsig=%.1f sigma_min=%.1f, %g Hz, fenêtre %d, trou max %g ms"
              % (a.hampel_k, a.hampel_nsig, a.hampel_min_sigma, FS, WS, a.max_gap_ms), ""] + lines + [
              "", "Total : " + ", ".join(f"{k}={v}" for k, v in tot.items()), "",
              "Fenêtres par scénario et activité :", summary.to_string()]
    open(os.path.join(a.out, "rapport.txt"), "w").write("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
