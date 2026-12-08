"""Builds the Kaggle notebook from src/onestep_train.py. Run from the repository root:
    python tools/build_ablation_notebook.py                          -> notebooks/meanflow_ablation_multisession.ipynb
    python tools/build_ablation_notebook.py smoke WORK INPUT DEADLINE_S  -> notebooks/smoke_ablation.ipynb (CPU smoke test)"""
import json, sys, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
script = (ROOT / "src" / "onestep_train.py").read_text()
smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
if smoke:
    S_WORK, S_INPUT, S_DEADLINE = sys.argv[2], sys.argv[3], float(sys.argv[4])


def md(s):
    return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s):
    return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


settings = f'''
# ---- settings ----
SESSION_START = __import__("time").time()       # keep first: Kaggle's 12-hour clock starts about here
ARMS = ["meanflow", "ot", "curriculum", "ot_curriculum"]
SEEDS = {[0, 1] if smoke else [0, 1, 2, 3]}
TOTAL_STEPS = {30 if smoke else 9000}            # optimizer steps per run (same for every arm: GPU speed cannot bias it)
EVAL_EVERY_STEPS = {10 if smoke else 1500}       # one-step FID on 10k samples at these steps
EXTRA_ARGS = {'"--fake_data --no_fid --ch 32 --batch 16 --warmup 5 --diag_every 10 --diag_probe 64 --final_probe 64 --final_reserve_min 0 --eval_n 64"' if smoke else '""'}
WORK = {repr(S_WORK) if smoke else '"/kaggle/working"'}
INPUT_ROOT = {repr(S_INPUT) if smoke else '"/kaggle/input"'}  # earlier sessions' outputs, added with Add Input
DEADLINE = SESSION_START + {S_DEADLINE if smoke else "11.6 * 3600"}   # runs pause and checkpoint before this
MIN_MINUTES_TO_START = {0.05 if smoke else 45}   # no new run starts with less time than this left
POLL_SECONDS = {1 if smoke else 600}

import os, subprocess, sys, time, json, glob, shutil
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
{"" if smoke else """import urllib.request
try:
    urllib.request.urlopen("https://pypi.org", timeout=15)
except Exception:
    raise SystemExit("No internet. Settings -> Internet: On (needs a phone-verified Kaggle account), then run again.")
# --no-deps: never let pip touch Kaggle's own torch / torchvision / numpy
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "pytorch-fid"], check=True)"""}
import torch
N_GPU = torch.cuda.device_count()
print("GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)])
if N_GPU == 0 and {not smoke}:
    raise SystemExit("No GPU. Settings -> Accelerator: GPU T4 x2, then run again.")
'''

restore = '''
# bring back runs from earlier sessions (their output added with Add Input), keeping the most advanced copy of each
def progress(d):
    if os.path.exists(os.path.join(d, "final.json")):
        return (1, 10 ** 9)
    try:
        return (0, json.load(open(os.path.join(d, "progress.json")))["step"])   # written with every checkpoint
    except Exception:
        return (0, -1)

os.makedirs("runs", exist_ok=True)
found = {}
for cfg in glob.glob(os.path.join(INPUT_ROOT, "**", "runs", "*", "config.json"), recursive=True):
    d = os.path.dirname(cfg); name = os.path.basename(d)
    if (os.path.realpath(d) + os.sep).startswith(os.path.realpath(WORK) + os.sep):   # skip this session's own folder
        continue
    if name not in found or progress(d) > progress(found[name]):
        found[name] = d
for name, d in found.items():
    dst = os.path.join("runs", name)
    if progress(d) > progress(dst):
        shutil.rmtree(dst, ignore_errors=True); shutil.copytree(d, dst)
for f in ["cifar10_train_uint8.npy", "cifar10_train_fid_stats.npz"]:
    hits = glob.glob(os.path.join(INPUT_ROOT, "**", f), recursive=True)
    if hits and not os.path.exists(f):
        shutil.copy(hits[0], f)

JOBS = [(arm, seed) for seed in SEEDS for arm in ARMS]   # seed by seed: each session finishes whole comparisons
def state(arm, seed):
    d = os.path.join("runs", f"{arm}_s{seed}")
    done, step = progress(d)
    return "done" if done else ("paused at step %d" % step if step > 0 else "to do")
print(f"restored {len(found)} run folder(s) from earlier sessions")
for arm, seed in JOBS:
    print(f"  {arm}_s{seed}: {state(arm, seed)}")
'''

prepare = '''
# CIFAR-10 and the FID reference statistics (50k training images); cached, so later sessions skip the download
r = subprocess.run([sys.executable, "onestep_train.py", "--prepare_only"] + EXTRA_ARGS.split(), capture_output=True, text=True)
print("\\n".join(l for l in (r.stdout + r.stderr).splitlines() if "%|" not in l and "arn" not in l)[-2000:])
assert r.returncode == 0, "preparing the data failed: read the error above"
'''

quick = f'''
# quick check (a few minutes): short runs of the plain and the full arm on each GPU, FID included.
# Each run is paused halfway and then resumed, so the resume path that later sessions use is tested
# on this GPU too. An error shows now and not hours into the session.
QUICK_STEPS, QUICK_PAUSE = {6 if smoke else 30}, {3 if smoke else 14}
def quick(arm, gpu, pause):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [sys.executable, "onestep_train.py"] + EXTRA_ARGS.split() + [
        "--arm", arm, "--seed", "99", "--out", "gpu_check", "--total_steps", str(QUICK_STEPS),
        "--eval_every_steps", "{3 if smoke else 15}", "--eval_n", "{64 if smoke else 1000}", "--final_n", "{64 if smoke else 1000}",
        "--diag_every", "{3 if smoke else 10}", "--diag_probe", "{32 if smoke else 128}", "--final_probe", "{32 if smoke else 128}",
        "--warmup", "5", "--final_reserve_min", "0"] + (["--stop_after_steps", str(QUICK_PAUSE)] if pause else [])
    return subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

def run_phase(pause):
    if N_GPU >= 2:
        procs = [quick(a, g, pause) for a, g in pairs]
        return [(a, p, p.communicate()[0]) for (a, g), p in zip(pairs, procs)]
    res = []
    for a, g in pairs:
        p = quick(a, g, pause); res.append((a, p, p.communicate()[0]))
    return res

shutil.rmtree("gpu_check", ignore_errors=True)
pairs = [("ot_curriculum", 0), ("meanflow", 1 if N_GPU >= 2 else 0)]
ok = True
for phase, pause, must in [("first half, then pause", True, "PAUSED at step"), ("resume and finish", False, "resumed at step")]:
    print(f"--- quick check: {{phase}}")
    for a, p, out in run_phase(pause):
        print("\\n".join(l for l in out.splitlines() if "arn" not in l and "%|" not in l)[-1200:])
        good = p.returncode == 0 and must in out
        if not pause:
            good &= "DONE" in out and os.path.exists(os.path.join("gpu_check", f"{{a}}_s99", "final.json"))
        if not good:
            print(f"!! {{a}}: {{phase}} failed (exit code {{p.returncode}})")
        ok &= good
    if not ok:
        break
shutil.rmtree("gpu_check", ignore_errors=True)
assert ok, "the quick check failed: read the error above before the long runs"
print("quick check passed (pause and resume included)")
'''

schedule = '''
# run the queue: each GPU takes the next unfinished run; a run that the session's end interrupts is checkpointed
# and resumes in the next session
os.makedirs("logs", exist_ok=True)
queue = [(a, s) for a, s in JOBS if state(a, s) != "done"]
gpus = list(range(max(N_GPU, 1)))
running, failed, finished = {}, [], []

def launch(arm, seed, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [sys.executable, "onestep_train.py"] + EXTRA_ARGS.split() + [
        "--arm", arm, "--seed", str(seed), "--total_steps", str(TOTAL_STEPS),
        "--eval_every_steps", str(EVAL_EVERY_STEPS), "--deadline", str(DEADLINE)]
    return subprocess.Popen(cmd, env=env, stdout=open(f"logs/{arm}_s{seed}.out", "a"), stderr=subprocess.STDOUT)

def tail(name, n=2):
    try:
        return "".join(l for l in open(f"logs/{name}.out").readlines()[-n:])
    except FileNotFoundError:
        return ""

print(f"{len(queue)} run(s) left: {[f'{a}_s{s}' for a, s in queue]}")
start = time.time()
while queue or running:
    for g in list(running):
        p, name = running[g]
        if p.poll() is not None:
            del running[g]
            if p.returncode != 0:
                failed.append(name); print(f"!! {name} failed (exit {p.returncode}):\\n{tail(name, 30)}")
            else:
                finished.append(name); print(f"== {name}: {tail(name, 1).strip()}")
    left_min = (DEADLINE - time.time()) / 60
    for g in gpus:
        if g not in running and queue and left_min > MIN_MINUTES_TO_START:
            arm, seed = queue.pop(0)
            running[g] = (launch(arm, seed, g), f"{arm}_s{seed}")
            print(f">> GPU {g}: started {arm}_s{seed} ({left_min / 60:.1f} h left in the session)")
    if not running:
        break
    time.sleep(POLL_SECONDS)
    print(f"--- {(time.time() - start) / 3600:.2f} h");
    for g, (p, name) in running.items():
        print(f"GPU {g}: {tail(name, 1).strip()}")
print("session queue ended; failed:", failed or "none")
'''

results_cell = '''
# results so far (all sessions): mean +- std over seeds, and each arm's difference from plain MeanFlow on the same seed
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from IPython.display import Image, display
rows = []
for f in sorted(glob.glob("runs/*/final.json")):
    r = json.load(open(f)); r["run"] = os.path.basename(os.path.dirname(f)); rows.append(r)
runs = pd.DataFrame(rows)
order = [a for a in ARMS]
fids = [c for c in runs.columns if c.startswith("fid") and c.endswith("step")] if len(runs) else []
if len(runs):
    runs.to_csv("ablation_runs.csv", index=False)
if len(runs) and not fids:
    print(f"{len(runs)} finished run(s), but none has an FID value")
elif len(runs):
    summ = runs.groupby("arm")[fids].agg(["mean", "std", "count"]).reindex([a for a in order if a in set(runs.arm)])
    print("FID by arm (lower is better):"); print(summ.round(2).to_string()); summ.to_csv("ablation_summary.csv")
    if "meanflow" in set(runs.arm):
        base = runs[runs.arm == "meanflow"].set_index("seed")
        print("\\nDifference from plain MeanFlow on the same seed (negative = better):")
        for a in order[1:]:
            sub = runs[runs.arm == a].set_index("seed")
            common = sorted(set(sub.index) & set(base.index))
            if common:
                for c in fids:
                    dlt = sub.loc[common, c] - base.loc[common, c]
                    print(f"  {a:14s} {c}: {dlt.mean():+7.2f} (sd {dlt.std() if len(dlt) > 1 else float('nan'):.2f}, seeds {common})")
else:
    print("no finished runs yet")

# FID-10k (one step) during training, mean over seeds
fig, ax = plt.subplots(figsize=(5.5, 3.8))
for a in order:
    pts = []
    for f in glob.glob(f"runs/{a}_s*/fid.jsonl"):
        for l in open(f):
            d = json.loads(l)
            if d.get("tag", "").startswith("step") and "fid10k_1step" in d:
                pts.append((d["step"], d["fid10k_1step"]))
    if pts:
        df = pd.DataFrame(pts, columns=["step", "fid"]).groupby("step").fid.mean()
        ax.plot(df.index, df.values, marker="o", label=a)
ax.set_xlabel("training step"); ax.set_ylabel("one-step FID-10k (mean over seeds)"); ax.legend(); fig.tight_layout()
fig.savefig("fid_vs_steps.png", dpi=150); plt.show()

# gradient conflict during training: fixed probe set (same samples every time), mean over seeds
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for a in order:
    pts = [json.loads(l) for f in glob.glob(f"runs/{a}_s*/diag.jsonl") for l in open(f)]
    pts = [q for q in pts if q.get("probe") == "fixed_v2"]
    if pts:
        df = pd.DataFrame(pts).groupby("step")[["cos", "ratio_tc_fm"]].mean()
        axs[0].plot(df.index, df["cos"], marker=".", label=a)
        axs[1].plot(df.index, df["ratio_tc_fm"], marker=".", label=a)
axs[0].axhline(0, color="grey", lw=0.8); axs[0].set_ylabel("cosine (FM part, consistency part)")
axs[1].set_yscale("log"); axs[1].set_ylabel("|grad consistency| / |grad FM|")
for ax in axs:
    ax.set_xlabel("training step"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("gradient_conflict.png", dpi=150); plt.show()

# end-of-run conflict on each run's EMA model (4096 fixed probe samples) and its link to FID
conf = []
for f in sorted(glob.glob("runs/*/final.json")):
    r = json.load(open(f))
    if "final_conflict" in r:
        c = r["final_conflict"]
        conf.append({"arm": r["arm"], "seed": r["seed"], "cos": c["cos"], "cos_long": c.get("cos_long"),
                     "ratio_tc_fm": c["ratio_tc_fm"], **{k: r[k] for k in r if k.startswith("fid50k")}})
if conf:
    cdf = pd.DataFrame(conf); cdf.to_csv("final_conflict.csv", index=False)
    print("End-of-run gradient conflict (EMA model):")
    print(cdf.groupby("arm")[["cos", "cos_long", "ratio_tc_fm"]].agg(["mean", "std", "count"]).reindex(
        [a for a in order if a in set(cdf.arm)]).round(3).to_string())
    k2 = "fid50k_2step" if "fid50k_2step" in cdf else None
    if k2 and len(cdf) >= 3:
        fig, ax = plt.subplots(figsize=(5, 3.8))
        for a in order:
            sub = cdf[cdf.arm == a]
            if len(sub): ax.scatter(sub["cos"], sub[k2], label=a)
        rho = cdf[["cos", k2]].corr(method="spearman").iloc[0, 1]
        ax.set_xlabel("end-of-run cosine (FM part, consistency part)"); ax.set_ylabel("two-step FID-50k")
        ax.set_title(f"Spearman rho = {rho:.2f} (n = {len(cdf)})"); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig("conflict_vs_fid.png", dpi=150); plt.show()

for a in order:
    g = f"runs/{a}_s0/samples_final_1step.png"
    if os.path.exists(g):
        print(g); display(Image(g))

left = [f"{a}_s{s}" for a, s in JOBS if state(a, s) != "done"]
print(f"\\n{len(JOBS) - len(left)}/{len(JOBS)} runs done.")
if left:
    print("Still to run:", left)
    print("Next session: open this notebook, Add Input -> Your Work -> this notebook (latest version's output), "
          "then Save Version -> Save & Run All. Finished runs are kept and paused runs resume.")
else:
    print("All runs done.")
'''

backfill = """
# end-of-run gradient conflict for runs that finished in earlier sessions without it (about a minute each, both GPUs)
todo = []
for f in sorted(glob.glob("runs/*/final.json")):
    if "final_conflict" not in json.load(open(f)):
        cfg = json.load(open(os.path.join(os.path.dirname(f), "config.json")))
        todo.append((cfg["arm"], cfg["seed"]))
print("to analyze:", [f"{a}_s{s}" for a, s in todo] or "none")
def analyze(arm, seed, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    return subprocess.Popen([sys.executable, "onestep_train.py"] + EXTRA_ARGS.split() + ["--arm", arm, "--seed", str(seed), "--analyze_only"],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
ng = max(N_GPU, 1)
for i in range(0, len(todo), ng):
    batch = [analyze(a, s, k) for k, (a, s) in enumerate(todo[i:i + ng])]
    for p in batch:
        out, _ = p.communicate()
        print("\\n".join(l for l in out.splitlines() if "arn" not in l)[-400:])
"""

cells = [
    md("""
# Ablation: what makes one-step MeanFlow train better on CIFAR-10?

Four arms, three seeds each (12 runs). Every arm uses the same model, batch, optimizer, time sampler, loss weight and **number of steps**:

| Arm | Optimal-transport pairing | Short-to-long interval curriculum |
|---|---|---|
| `meanflow` | no | no |
| `ot` | yes | no |
| `curriculum` | no | yes |
| `ot_curriculum` | yes | yes |

A run with seed *k* starts from the same initial weights in every arm, so arms can be compared seed by seed. Each run logs one-step FID-10k every 1500 steps. Every 500 steps it logs the gradient conflict between the two parts of the MeanFlow loss, measured on a fixed probe set of 1024 samples that is the same in every arm and seed. At the end it measures the conflict once more on the final model with 4096 samples. At the end it reports one-step and two-step FID-50k.

**12 runs do not fit in one 12-hour session.** On 2× T4, a session finishes about 4 runs (both GPUs, 2 runs each). The notebook keeps state across sessions:
1. **Session 1:** Settings → Accelerator **GPU T4 x2**, Internet **On** → Save Version → Save & Run All.
2. **Each later session:** Add Input → Your Work → *this notebook* (its latest output) → Save Version → Save & Run All. Finished runs are kept. A run the session end interrupted resumes from its checkpoint. The rest continue in order: seed 0 for all arms, then seed 1, then seed 2.
3. After about 3 sessions all 12 are done. The last cell prints the table with mean ± std per arm and each arm's difference from plain MeanFlow.

The results cell works after any session, using whatever has finished.
"""),
    code(settings),
    code("%%writefile onestep_train.py\n" + script),
    code(restore),
    code(prepare),
    code(quick),
    code(backfill),
    code(schedule),
    code(results_cell),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / ("smoke_ablation.ipynb" if smoke else "meanflow_ablation_multisession.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out)
