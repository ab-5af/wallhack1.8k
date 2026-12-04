#!/usr/bin/env python3
"""Étape 6 (bonus) : démo en direct « rien / marche / marche + bras ».

Lit le port série du récepteur (ou rejoue un CSV), garde les dernières secondes de paquets et, toutes les
--step secondes, traite les ~4 dernières secondes avec EXACTEMENT la chaîne de build_dataset.py
(amplitude 52 sous-porteuses dans l'ordre 38-63 puis 1-26, Hampel, rééchantillonnage 100 Hz, 401 points).

Deux modes :
  variance : statistique = coefficient de variation (écart-type / moyenne) dans le temps de l'amplitude moyenne
             sur les 52 sous-porteuses. Le rapport écart-type / moyenne rend la statistique peu sensible au gain
             du récepteur. Deux seuils : t1 (rien / présence), t2 (marche / marche + bras).
             Les seuils viennent de --calibrate (calculés sur le dataset).
  model    : le modèle de train.py (state_dict) prédit la classe de la fenêtre.

  python live_demo.py --calibrate                      # calcule thresholds.json à partir de dataset/
  python live_demo.py --mode variance
  python live_demo.py --mode model --model runs/<run>/best_model.pt
  python live_demo.py --mode variance --replay data/los_z1_marche_s01.csv --fast   # test sans matériel
"""
import argparse, collections, csv, json, os, sys, time
import numpy as np
from build_dataset import SUB_IDX, hampel, resample, FS, WS
from collect import check_row, SerialSource, DEFAULT_PORT

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["rien", "marche", "marche + bras", "présence"]
WIN_S = (WS - 1) / FS          # 4,0 s


def cv_stat(win):
    """win : [401, 52]. Coefficient de variation de l'amplitude moyenne dans le temps."""
    m = win.mean(axis=1)
    return float(m.std() / max(m.mean(), 1e-6))


def best_threshold(neg, pos):
    """Seuil qui maximise la précision équilibrée entre deux groupes (pos au-dessus du seuil)."""
    cand = np.unique(np.concatenate([neg, pos]))
    best_t, best_acc = None, -1
    for t in cand:
        acc = 0.5 * ((neg < t).mean() + (pos >= t).mean())
        if acc > best_acc:
            best_t, best_acc = float(t), float(acc)
    return best_t, best_acc


def calibrate(dataset_dir, out_path, stride=100):
    sys.path.insert(0, HERE)
    from train import load_recordings
    recs = load_recordings(dataset_dir)
    stats = {0: [], 1: [], 2: []}
    for r in recs:
        last = -10**9
        for s in r["starts"]:
            if s - last >= stride:
                stats[r["label"]].append(cv_stat(r["amp"][s:s + WS]))
                last = s
    for c in stats:
        stats[c] = np.array(stats[c])
        if len(stats[c]):
            q = np.percentile(stats[c], [10, 50, 90])
            print(f"classe {c} ({LABELS[c]}) : {len(stats[c])} fenêtres, CV p10/p50/p90 = "
                  f"{q[0]:.4f} / {q[1]:.4f} / {q[2]:.4f}")
    if not len(stats[0]) or not (len(stats[1]) or len(stats[2])):
        raise SystemExit("Il faut des fenêtres de la classe 0 et d'au moins une classe de présence.")
    t1, acc1 = best_threshold(stats[0], np.concatenate([stats[1], stats[2]]))
    res = {"t1": t1, "acc_equilibree_t1": acc1, "stride": stride, "dataset": dataset_dir}
    print(f"t1 (rien / présence) = {t1:.4f}, précision équilibrée {acc1:.3f}")
    if len(stats[1]) and len(stats[2]):
        t2, acc2 = best_threshold(stats[1], stats[2])
        print(f"t2 (marche / marche + bras) = {t2:.4f}, précision équilibrée {acc2:.3f}")
        if acc2 < 0.7:
            print("   -> marche et marche + bras se séparent mal par la variance : t2 n'est pas gardé, la démo par"
                  " variance affichera seulement « rien / présence ». Distinguer les deux, c'est le rôle du modèle.")
            res.update({"t2_rejete": t2, "acc_equilibree_t2": acc2})
        else:
            res.update({"t2": t2, "acc_equilibree_t2": acc2})
    print("Attention : seuils calculés et mesurés sur les mêmes fenêtres (pas de test séparé) : "
          "précision optimiste.")
    json.dump(res, open(out_path, "w"), indent=2)
    print(f"-> {out_path}")


class FastReplay:
    """Rejoue un CSV aussi vite que possible (le temps vient de local_timestamp, pas de l'horloge)."""
    def __init__(self, path):
        csv.field_size_limit(10**7)
        with open(path) as f:
            r = csv.reader(f)
            next(r)
            self.rows = [row[:25] for row in r]
        self.i = 0

    def flush(self):
        pass

    def readline(self):
        if self.i >= len(self.rows):
            raise EOFError
        row = self.rows[self.i]
        self.i += 1
        return ",".join(f'"{x}"' if k == 24 else x for k, x in enumerate(row))


class RealtimeReplay(FastReplay):
    def readline(self):
        time.sleep(0.011)
        return super().readline()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["variance", "model"], default="variance")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--dataset", default=os.path.join(HERE, "dataset"))
    p.add_argument("--thresholds", default=os.path.join(HERE, "thresholds.json"))
    p.add_argument("--model", help="state_dict produit par train.py")
    p.add_argument("--port", default=DEFAULT_PORT)
    p.add_argument("--replay", help="CSV à rejouer au lieu du port série")
    p.add_argument("--fast", action="store_true", help="avec --replay : sans attendre le temps réel")
    p.add_argument("--step", type=float, default=1.0, help="secondes entre deux décisions")
    p.add_argument("--smooth", type=int, default=1, help="vote majoritaire sur les N dernières décisions")
    p.add_argument("--hampel-k", type=int, default=5)
    p.add_argument("--hampel-nsig", type=float, default=3.0)
    p.add_argument("--hampel-min-sigma", type=float, default=1.0)
    a = p.parse_args()

    if a.calibrate:
        calibrate(a.dataset, a.thresholds)
        return

    if a.mode == "variance":
        if not os.path.exists(a.thresholds):
            sys.exit(f"{a.thresholds} absent : lance d'abord --calibrate.")
        th = json.load(open(a.thresholds))
    else:
        if not a.model:
            sys.exit("--model requis en mode model.")
        import torch
        from train import build_model
        from train import normalize
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(a.model)), "config.json")
        norm = json.load(open(cfg_path)).get("norm", "none") if os.path.exists(cfg_path) else "none"
        print(f"Modèle {a.model} | normalisation : {norm}")
        state = torch.load(a.model, map_location="cpu", weights_only=True)
        model = build_model(state["classifier.1.weight"].shape[0])
        model.load_state_dict(state)
        model.eval()

    if a.replay:
        src = FastReplay(a.replay) if a.fast else RealtimeReplay(a.replay)
    else:
        src = SerialSource(a.port)
    src.flush()

    buf = collections.deque()          # (timestamp µs, amplitude [52])
    keep_us = (WIN_S + 1.0) * 1e6       # 1 s de marge pour les bords du filtre de Hampel
    next_t, last_ts = None, None
    last_raw, wrap_off = None, 0
    votes = collections.deque(maxlen=a.smooth)
    n_bad = 0
    print(f"Mode {a.mode} | décision toutes les {a.step} s sur {WIN_S:.1f} s | Ctrl+C pour arrêter")
    try:
        while True:
            try:
                line = src.readline()
            except EOFError:
                break
            if not line.startswith("CSI_DATA"):
                continue
            row = next(csv.reader([line]))
            ok, _ = check_row(row)
            if not ok:
                n_bad += 1
                continue
            raw_ts = int(row[18]) % (1 << 32)            # compteur 32 bits affiché en signé : voir unwrap32
            if last_raw is not None and raw_ts < last_raw and last_raw - raw_ts > (1 << 31):
                wrap_off += 1 << 32                       # tour de compteur
            last_raw = raw_ts
            ts = raw_ts + wrap_off
            if last_ts is not None and (ts <= last_ts or ts - last_ts > 1_000_000):
                buf.clear()                      # saut de timestamp : on repart de zéro
                next_t = None
                votes.clear()
            last_ts = ts
            v = np.asarray(json.loads(row[24]), dtype=np.float32)
            buf.append((ts, np.hypot(v[0::2], v[1::2])[SUB_IDX]))
            while buf and ts - buf[0][0] > keep_us:
                buf.popleft()
            if next_t is None:
                next_t = ts + keep_us            # première décision quand le tampon est plein
            if ts < next_t:
                continue
            next_t = ts + a.step * 1e6
            tss = np.array([b[0] for b in buf], dtype=np.int64)
            amp = np.stack([b[1] for b in buf])
            filt, _ = hampel(amp, a.hampel_k, a.hampel_nsig, a.hampel_min_sigma)
            _, res, gap = resample(tss, filt)
            if len(res) < WS:
                continue
            win, wgap = res[-WS:], gap[-WS:]
            note = "  (trou > 100 ms dans la fenêtre)" if (wgap > 0.1).any() else ""
            cv = cv_stat(win)
            if a.mode == "variance":
                c = 0 if cv < th["t1"] else (2 if "t2" in th and cv >= th["t2"] else 1)
                if c == 1 and "t2" not in th:
                    c = 3                                # présence, sans distinguer les deux marches
                detail = f"CV {cv:.4f} (t1 {th['t1']:.4f}" + (f", t2 {th['t2']:.4f})" if "t2" in th else ")")
            else:
                with torch.no_grad():
                    prob = torch.softmax(model(torch.from_numpy(np.ascontiguousarray(normalize(win.T, norm)))[None, None].float()),
                                         1)[0].numpy()
                c = int(prob.argmax())
                detail = "p = " + " / ".join(f"{x:.2f}" for x in prob) + f" | CV {cv:.4f}"
            votes.append(c)
            shown = collections.Counter(votes).most_common(1)[0][0]
            print(f"t = {ts / 1e6:9.1f} s   {LABELS[shown]:14s} {detail}{note}", flush=True)
    except KeyboardInterrupt:
        pass
    print(f"\nLignes rejetées : {n_bad}")


if __name__ == "__main__":
    main()
