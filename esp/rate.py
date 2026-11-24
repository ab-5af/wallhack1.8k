import sys, time, statistics, serial

port = sys.argv[1]
duration = int(sys.argv[2]) if len(sys.argv) > 2 else 60
prefix = sys.argv[3] if len(sys.argv) > 3 else "CSI_DATA"
baud = int(sys.argv[4]) if len(sys.argv) > 4 else 115200

ser = serial.Serial()
ser.port, ser.baudrate, ser.timeout = port, baud, 1
ser.open()

counts = [0] * duration
t0 = time.time()
while (elapsed := time.time() - t0) < duration:
    line = ser.readline().decode(errors="ignore")
    if line.startswith(prefix):
        counts[min(int(elapsed), duration - 1)] += 1

print("paquets par seconde :", counts)
print("moyenne %.1f  écart-type %.1f  min %d  max %d" %
      (statistics.mean(counts), statistics.pstdev(counts), min(counts), max(counts)))
