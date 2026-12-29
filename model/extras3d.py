"""How much a small building mistake changes the readings: channels cast too deep or too shallow, thinner or thicker latex, probe off center. Runs after grid3d.py."""
import subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
T = sys.argv[2]; env = dict(os.environ, MKL_NUM_THREADS=T, OMP_NUM_THREADS=T, OPENBLAS_NUM_THREADS="1", KMP_BLOCKTIME="0")
C = lambda dz: f"channels=[(7,{6.5+dz}),(14,{6.5+dz}),(4,{14+dz})]"
J = [(f"import readings3d as r; r.run(8.,{P}.,'main',2.2,{a},name='{n}_{P}')", f"{n}_{P}") for n, a in (("shallow", C(-.5)), ("deep", C(.5)), ("thin", "latex=(400.,.12)"), ("thick", "latex=(400.,.18)"), ("bare", "latex=(0.,.15)")) for P in (0, 10)]
def one(j):
    if j[1] == "off": r = subprocess.run([sys.executable, "why_force/offcenter.py", *j[0]], env=env, capture_output=True, text=True)
    elif os.path.exists(f"states3d/{j[1]}.json"): return
    else: r = subprocess.run([sys.executable, "-c", j[0]], env=env, capture_output=True, text=True)
    print(r.stdout.strip() if r.returncode == 0 else j[1] + " FAILED " + r.stderr[-300:], flush=True)
with ThreadPoolExecutor(int(sys.argv[1])) as ex: list(ex.map(one, [((e, p), "off") for e, p in (("8", "0"), ("8", "10"))] + J))
print("extras done")
