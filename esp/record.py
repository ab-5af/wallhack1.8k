import sys, csv, time, serial

port, out, label, duration = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
HEADER = ["type","id","mac","rssi","rate","sig_mode","mcs","bandwidth","smoothing",
          "not_sounding","aggregation","stbc","fec_coding","sgi","noise_floor","ampdu_cnt",
          "channel","secondary_channel","local_timestamp","ant","sig_len","rx_state",
          "len","first_word","data","class"]
ser = serial.Serial(port, 921600, timeout=1)
n = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(HEADER)
    t0 = time.time()
    while time.time() - t0 < duration:
        line = ser.readline().decode(errors="ignore").strip()
        if not line.startswith("CSI_DATA"):
            continue
        row = next(csv.reader([line]))
        if len(row) != 25:
            continue
        w.writerow(row + [label])
        n += 1
print(n, "paquets enregistrés dans", out)
