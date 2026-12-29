"""Runs every gel the proposal needs with the large-movement 3D model, a few at a time. Skips finished ones. python grid3d.py workers threads"""
import subprocess, sys, os, time
from concurrent.futures import ThreadPoolExecutor
W, T = int(sys.argv[1]), sys.argv[2]; X = (0, 5/12, 5/6, 1.25); J = [(8, 0, "main", 2.2), (8, 10, "main", 2.2), (8, 0, "clamped", 2.2), (8, 10, "clamped", 2.2), (8, 0, "nochannels", 2.2)]
J += [(e, round(e * x, 4), "main", 2.2) for e in (4, 12, 6, 10, 8) for x in X]; J = list(dict.fromkeys(J)); J += [(8, 0, "main", 1.6), (8, 10, "main", 1.6), (4, 5, "main", 1.6), (12, 15, "main", 1.6)]
env = dict(os.environ, MKL_NUM_THREADS=T, OMP_NUM_THREADS=T, OPENBLAS_NUM_THREADS="1", KMP_BLOCKTIME="0")
def one(j):
    n = f"{j[2]}_{j[0]:g}_{j[1]:g}_{j[3]:g}"
    if os.path.exists(f"states3d/{n}.json"): return
    r = subprocess.run([sys.executable, "readings3d.py", *map(str, j)], env=env, capture_output=True, text=True); print((r.stdout.strip().split("\n")[-1] if r.returncode == 0 else f"{n} FAILED " + r.stderr[-300:]), flush=True)
t = time.time()
with ThreadPoolExecutor(W) as ex: list(ex.map(one, J))
print("all done", round(time.time() - t), "s")
