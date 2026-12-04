#!/usr/bin/env python3
"""Collecte guidée de CSI pour la Phase 3 (ESS, système 1 : 2 ESP32-S3 nues).

Une session = une passe sur les 3 classes (ordre tiré au hasard), dans un scénario et une zone donnés.
Pour chaque enregistrement : annonce à l'écran, compte à rebours, enregistrement de
(durée + 2 x coupe) secondes, puis écriture de deux fichiers :
  raw/<nom>.csv  : tout ce qui a été reçu (lignes CSI_DATA brutes, aucune n'est jetée)
  <nom>.csv      : lignes valides seulement, sans les `--trim` premières et dernières secondes
                   (coupe calculée sur local_timestamp du récepteur)
Nom : <scénario>_<zone>_<activité>_s<session>.csv, par ex. los_z1_marche_s03.csv
Chaque enregistrement ajoute une ligne à sessions.csv (comptes, débit, trous, participant).

Exemples :
  python3 collect.py --scenario los --zone z1 --session 1 --participant P1
  python3 collect.py --scenario nlos --zone z1 --session 1 --participant P1 --duration 60
  python3 collect.py --replay ../data/demo_marche.csv ...   # test sans matériel
"""
import argparse, csv, json, os, random, sys, time
from datetime import datetime

KNOWN_PORTS = [  # récepteur : prise UART (puce CH340) ou prise USB native de l'ESP32-S3 (les deux envoient les CSI)
    "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94128052-if00",
    "/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_A4:CB:8F:D3:5A:B0-if00",
]
DEFAULT_PORT = next((p for p in KNOWN_PORTS if os.path.exists(p)), KNOWN_PORTS[0])
BAUD = 2000000  # 04/12 : 921600 saturé (lignes ~900 o à 91 Hz = 82 ko/s sur 92 max)
HEADER = ["type", "id", "mac", "rssi", "rate", "sig_mode", "mcs", "bandwidth", "smoothing",
          "not_sounding", "aggregation", "stbc", "fec_coding", "sgi", "noise_floor", "ampdu_cnt",
          "channel", "secondary_channel", "local_timestamp", "ant", "sig_len", "rx_state",
          "len", "first_word", "data", "class"]
CLASSES = {0: ("vide", "AUCUNE PRÉSENCE : sortez de la zone, personne ne bouge entre les cartes"),
           1: ("marche", "MARCHE : marchez normalement dans la zone, bras le long du corps"),
           2: ("marchebras", "MARCHE + BRAS : marchez en faisant des gestes des bras")}
WINDOW_S = 4.0
CSI_LEN = 256
csv.field_size_limit(10**7)


def check_row(row):
    """Renvoie (ok, raison). Une ligne valide a 25 champs, un JSON valide de 256 entiers."""
    if len(row) != 25 or row[0] != "CSI_DATA":
        return False, "champs"
    try:
        v = json.loads(row[24])
    except ValueError:
        return False, "json"
    if not isinstance(v, list) or len(v) != CSI_LEN:
        return False, "taille"
    try:
        int(row[18])
    except ValueError:
        return False, "timestamp"
    return True, ""


PORT_HELP = ("Vérifie avec `ls /dev/serial/by-id/` que le récepteur apparaît (usb-1a86_... ou usb-Espressif_...), "
             "de préférence branché directement sur le PC, sans hub. Sinon, indique le port avec --port.")


class SerialSource:
    def __init__(self, port):
        import serial
        try:
            self.ser = serial.Serial(port, BAUD, timeout=0.05)
        except (serial.SerialException, OSError) as e:
            raise SystemExit(f"Impossible d'ouvrir {port} : {e}\n{PORT_HELP}")
        self.buf = b""
        self.pending = []

    def flush(self):
        try:
            self.ser.reset_input_buffer()
        except OSError as e:
            raise SystemExit(f"Port série perdu ({e}) : le récepteur a été débranché ou le hub USB a redémarré.\n"
                             + PORT_HELP)
        self.buf, self.pending = b"", []

    def readline(self):
        """Lecture par blocs. 04/12 : ser.readline() lit octet par octet ; avec des lignes de ~900 o à 91 Hz,
        le tampon du noyau débordait (jusqu'à 30 % de lignes perdues ou coupées). Par blocs : 0 perte."""
        try:
            if not self.pending:
                self.buf += self.ser.read(max(self.ser.in_waiting, 1))
                *done, self.buf = self.buf.split(b"\n")
                self.pending = [l.decode(errors="ignore").strip() for l in done]
            return self.pending.pop(0) if self.pending else ""
        except OSError as e:
            raise SystemExit(f"Port série perdu pendant l'enregistrement ({e}). Rien n'a été écrit pour cet "
                             "enregistrement : refais-le.\n" + PORT_HELP)


class ReplaySource:
    """Rejoue un CSV existant au rythme de ses local_timestamp (pour tester sans matériel)."""
    def __init__(self, path):
        with open(path) as f:
            r = csv.reader(f)
            next(r)
            self.lines = [",".join(json.dumps(x) if i == 24 else x for i, x in enumerate(row[:25]))
                          for row in r]
        self.i = 0

    def flush(self):
        pass

    def readline(self):
        time.sleep(0.011)
        line = self.lines[self.i % len(self.lines)]
        self.i += 1
        return line


def countdown(n):
    for s in range(n, 0, -1):
        print(f"\r   départ dans {s} s ", end="", flush=True)
        time.sleep(1)
    print("\r   >>> ENREGISTREMENT <<<       ")


def record(src, seconds):
    lines = []
    src.flush()
    t0 = time.time()
    last = -1
    while time.time() - t0 < seconds:
        line = src.readline()
        if line.startswith("CSI_DATA"):
            lines.append(line)
        left = int(seconds - (time.time() - t0))
        if left != last:
            print(f"\r   reste {left:3d} s  paquets reçus : {len(lines)}", end="", flush=True)
            last = left
    print()
    return lines


def process(lines, label, trim_s):
    """Sépare valides / rejetées, puis coupe trim_s secondes au début et à la fin."""
    rejects = {"champs": 0, "json": 0, "taille": 0, "timestamp": 0}
    valid = []
    for line in lines:
        try:   # ligne série corrompue (ex. \r au milieu d'un champ, vu le 04/12) : rejet, pas plantage
            row = next(csv.reader([line]))
        except csv.Error:
            rejects["champs"] += 1
            continue
        ok, why = check_row(row)
        if ok:
            valid.append(row)
        else:
            rejects[why] += 1
    if not valid:
        return [], rejects, {}
    # Temps relatif reconstruit : un saut de local_timestamp en arrière ou de plus de 1 s
    # (redémarrage du récepteur, débordement du compteur 32 bits) compte comme une discontinuité
    # et vaut un intervalle nominal de 11 ms. Le dataset (étape 3) coupera les fenêtres à ces endroits.
    ts = [int(r[18]) % (1 << 32) for r in valid]   # compteur 32 bits affiché en signé : voir unwrap32
    rel = [0.0]
    disc = 0
    for a_, b_ in zip(ts, ts[1:]):
        d = (b_ - a_) / 1e6
        if d < -(1 << 31) / 1e6:                     # tour de compteur : pas une discontinuité
            d += (1 << 32) / 1e6
        if d <= 0 or d > 1.0:
            disc += 1
            d = 0.011
        rel.append(rel[-1] + d)
    kept, krel = [], []
    for r, t in zip(valid, rel):
        if trim_s <= t <= rel[-1] - trim_s:
            kept.append(r + [str(label)])
            krel.append(t)
    stats = {}
    if len(krel) > 1:
        dts = [(b - a) * 1e3 for a, b in zip(krel, krel[1:])]
        dur = krel[-1] - krel[0]
        stats = {"duree_s": round(dur, 2), "debit_hz": round(len(krel) / dur, 1),
                 "dt_max_ms": round(max(dts), 1), "trous_50ms": sum(d > 50 for d in dts),
                 "ts_non_croissants": disc,
                 "fenetres_4s": int(dur // WINDOW_S) if disc == 0 else 0}
        if disc:
            print(f"   ATTENTION : {disc} saut(s) de local_timestamp (récepteur redémarré ?). "
                  "Fenêtres non comptées : à vérifier, ou réenregistre.")
    return kept, rejects, stats


def write_csv(path, rows, header):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def tally(outdir):
    """Nombre de fenêtres de 4 s sans chevauchement déjà collectées, par scénario et classe."""
    path = os.path.join(outdir, "sessions.csv")
    tot = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            if r.get("fenetres_4s"):
                k = (r["scenario"], r["activite"])
                tot[k] = tot.get(k, 0) + int(r["fenetres_4s"])
    return tot


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=DEFAULT_PORT)
    p.add_argument("--replay", help="CSV à rejouer au lieu du port série (test)")
    p.add_argument("--scenario", required=True, choices=["los", "nlos"])
    p.add_argument("--zone", required=True, help="identifiant de zone, ex. z1")
    p.add_argument("--session", required=True, type=int)
    p.add_argument("--participant", required=True, help="pseudonyme, ex. P1 (jamais le nom)")
    p.add_argument("--classes", type=int, nargs="+", default=[0, 1],
                   help="protocole du 01/12 : 0 et 1 seulement (marche + bras retirée) ; 2 reste possible")
    p.add_argument("--duration", type=float, default=60, help="secondes gardées par enregistrement")
    p.add_argument("--trim", type=float, default=3, help="secondes coupées au début et à la fin")
    p.add_argument("--countdown", type=int, default=5)
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    p.add_argument("--seed", type=int, help="graine de l'ordre des classes (défaut : aléatoire)")
    a = p.parse_args()

    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    order = list(a.classes)
    rng = random.Random(a.seed)
    rng.shuffle(order)

    print(f"\nSession {a.session} | scénario {a.scenario.upper()} | zone {a.zone} | participant {a.participant}")
    print("Ordre des classes : " + " -> ".join(CLASSES[c][0] for c in order))
    print(f"Source : {a.replay or a.port}")
    if any(c != 0 for c in order):
        ans = input(f"Le participant {a.participant} a-t-il donné son accord pour être enregistré ? [oui/non] ")
        if ans.strip().lower() not in ("oui", "o", "yes", "y"):
            sys.exit("Pas d'accord : aucun enregistrement.")

    # Une session doit être enregistrée d'un seul tenant : chaque lancement redémarre le récepteur, qui mesure
    # un nouveau gain de référence. Mélanger deux lancements dans une session mélangerait deux échelles
    # d'amplitude (vu le 01/12 : vide 17,5 contre marche 8,6).
    existing = [f"{a.scenario}_{a.zone}_{CLASSES[c][0]}_s{a.session:02d}.csv" for c in order
                if os.path.exists(os.path.join(a.out, f"{a.scenario}_{a.zone}_{CLASSES[c][0]}_s{a.session:02d}.csv"))]
    if existing:
        sys.exit(f"Session {a.session} déjà commencée ({', '.join(existing)}). Une session se fait d'un seul "
                 "lancement : déplace ces fichiers dans data/rejet_.../ ou prends un autre numéro de session.")
    if a.replay:
        src = ReplaySource(a.replay)
    else:
        # Firmware v2 (01/12) : ouvrir le port redémarre le récepteur, qui mesure son gain de référence sur
        # ses 100 premiers paquets (≈ 1 s) puis le fige pour toute la session.
        input("\nPIÈCE VIDE, tout le monde immobile (gain de référence du récepteur). Entrée pour démarrer...")
        src = SerialSource(a.port)
        for s in range(5, 0, -1):
            print(f"\r   récepteur en démarrage, ne bougez pas : {s} s ", end="", flush=True)
            time.sleep(1)
        print("\r   gain de référence figé.                         ")
    log_path = os.path.join(a.out, "sessions.csv")
    log_new = not os.path.exists(log_path)
    log_fields = ["date", "fichier", "scenario", "zone", "activite", "classe", "session", "participant",
                  "recus", "valides_gardes", "rej_champs", "rej_json", "rej_taille", "rej_timestamp",
                  "duree_s", "debit_hz", "dt_max_ms", "trous_50ms", "ts_non_croissants", "fenetres_4s",
                  "trim_s", "source"]

    for c in order:
        act, consigne = CLASSES[c]
        name = f"{a.scenario}_{a.zone}_{act}_s{a.session:02d}.csv"
        dest = os.path.join(a.out, name)
        print(f"\n=== {consigne} ===")
        input("   Entrée quand tout le monde est en place...")
        countdown(a.countdown)
        lines = record(src, a.duration + 2 * a.trim)
        print("   >>> STOP <<<")
        write_csv(os.path.join(a.out, "raw", name), [[l] for l in lines], ["ligne_brute"])
        kept, rej, st = process(lines, c, a.trim)
        write_csv(dest, kept, HEADER)
        print(f"   {name} : {len(lines)} reçus, {len(kept)} gardés, rejetés {rej}")
        if st:
            print(f"   débit {st['debit_hz']} Hz, dt max {st['dt_max_ms']} ms, trous > 50 ms : {st['trous_50ms']}, "
                  f"fenêtres de 4 s : {st['fenetres_4s']}")
            if st["debit_hz"] < 80 or st["trous_50ms"] > 5:
                print("   ATTENTION : débit bas ou trous nombreux, vérifie l'émetteur (batterie, distance).")
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=log_fields)
            if log_new:
                w.writeheader()
                log_new = False
            w.writerow({"date": datetime.now().isoformat(timespec="seconds"), "fichier": name,
                        "scenario": a.scenario, "zone": a.zone, "activite": act, "classe": c,
                        "session": a.session, "participant": a.participant, "recus": len(lines),
                        "valides_gardes": len(kept), "rej_champs": rej["champs"], "rej_json": rej["json"],
                        "rej_taille": rej["taille"], "rej_timestamp": rej["timestamp"],
                        "trim_s": a.trim, "source": a.replay or a.port, **st})

    print("\nFenêtres de 4 s collectées (sans chevauchement) :")
    for (sc, act), n in sorted(tally(a.out).items()):
        print(f"   {sc:4s} {act:10s} {n:4d}")


if __name__ == "__main__":
    main()
