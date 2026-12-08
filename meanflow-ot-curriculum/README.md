# Straighter Pairs, Shorter Jumps: Coupling and Interval Curricula for Training MeanFlow on a Budget

Code, notebooks, results and paper source for

> **Straighter Pairs, Shorter Jumps: Coupling and Interval Curricula for Training MeanFlow on a Budget**
> Jiling Zhong and Ayan Momin, Department of Computer Science, Troy University

We study two cheap changes to how [MeanFlow](https://arxiv.org/abs/2505.13447) draws its training examples, on a
budget of two free Kaggle T4 GPUs:

- **Minibatch OT pairing**: each batch's noise is re-paired with its images by an exact assignment (Hungarian
  method) that minimizes the total squared distance.
- **Short-to-long interval curriculum**: the interval length `t - r` is capped at `g(τ) = g0 + (1 - g0)·min(1, τ/κ)`
  (`g0 = 0.05`, `κ = 0.4`), so training starts with short intervals and reaches the full range after 40% of the steps.

The paper shows in closed form that under the usual independent coupling the MeanFlow regression target carries noise
that no network can fit, that the OT coupling removes it, and that the interval length bounds how much the network's
Jacobian can amplify it. It then tests both changes in a controlled 2×2 study on CIFAR-10.

## Results so far

FID-50k on CIFAR-10 after 9,000 optimizer steps (14.6M-parameter U-Net, batch 128), mean ± standard deviation over
2 independent runs per arm. Lower is better.

| Arm | OT pairing | Curriculum | 1-step FID | 2-step FID |
|---|:-:|:-:|---|---|
| MeanFlow | | | 231.8 ± 10.9 | 103.1 ± 4.3 |
| + OT | ✓ | | 228.3 ± 6.8 | 88.0 ± 1.9 |
| + Curriculum | | ✓ | 223.5 ± 2.8 | **71.8 ± 9.8** |
| + Both | ✓ | ✓ | **217.6 ± 24.8** | 90.2 ± 34.4 |

- Each change on its own lowers two-step FID, and every run of either beats every plain-MeanFlow run.
- One-step FID does not separate the arms at this budget: the differences are within the run-to-run spread.
- The combination is not additive. Its two runs reach two-step FID 65.9 and 114.5.
- At the end of training, the gradients of the flow-matching and consistency parts of the loss point in opposite
  directions in 7 of 8 runs; OT pairing weakens this conflict on long intervals.

These are the models' absolute numbers at a very small budget, far from state-of-the-art CIFAR-10 FID. More runs per
arm are in progress; `paper/make_paper_assets.py --kaggle` updates every table and figure when they finish.

## Repository layout

```
src/onestep_train.py                        training, sampling, FID and gradient-conflict code (one file)
notebooks/meanflow_ablation_multisession.ipynb   Kaggle notebook for the 2×2 step-budget study (main experiment)
notebooks/time_budget_comparison.ipynb       Kaggle notebook for the 9.5-hour time-budget comparison
tools/build_ablation_notebook.py             builds the main notebook from src/onestep_train.py
results/*.csv                                results used in the paper
results/logs/*.log                           the Kaggle session logs those results come from
paper/                                       LaTeX source; make_paper_assets.py rebuilds every figure and table
```

## Run it on Kaggle (2× T4, free)

1. Kaggle → Create → New Notebook → File → Import Notebook → upload
   `notebooks/meanflow_ablation_multisession.ipynb`.
2. Settings: **Accelerator: GPU T4 x2**, **Internet: On** (needs a phone-verified account).
3. Save Version → **Save & Run All (Commit)**. One session runs for up to about 11.6 hours.
4. Runs that do not finish pause with a checkpoint. For the next session: open the notebook, **Add Input → Your Work →**
   this notebook's latest output, then Save & Run All again. Finished runs are kept and paused runs resume.

At the start of every session a quick check (a few minutes) trains each code path briefly on each GPU, pauses it,
resumes it and evaluates it, so that an error shows before the long runs. The results cell prints FID per arm
(mean ± sd), the end-of-run gradient statistics and the list of runs still to do.

Settings are at the top of the notebook: `SEEDS` (default `[0, 1, 2, 3]`), `TOTAL_STEPS` (9000) and
`EVAL_EVERY_STEPS` (1500).

## Run it locally

```bash
pip install -r requirements.txt
# prepare CIFAR-10 and the FID reference statistics once
python src/onestep_train.py --prepare_only --input_root .
# train one arm (arms: meanflow, ot, curriculum, ot_curriculum)
python src/onestep_train.py --arm ot --seed 0 --total_steps 9000 --input_root .
# a fast CPU smoke test on random images
python src/onestep_train.py --arm ot_curriculum --fake_data --no_fid --ch 32 --batch 16 --total_steps 12 \
    --eval_every_steps 6 --eval_n 64 --warmup 5 --diag_every 5 --diag_probe 32 --final_probe 32 \
    --final_reserve_min 0 --input_root .
```

Each run writes `runs/<arm>_s<seed>/`: `final.json` (FID-50k at one and two steps, end-of-run gradient statistics),
`fid.jsonl` (FID-10k during training), `diag.jsonl` (gradient conflict every 500 steps on a fixed probe set),
`log.jsonl`, sample grids and a checkpoint. A run started again with the same arguments resumes from its checkpoint.

Useful flags: `--deadline UNIX_TIME` pauses before that time; `--stop_after_steps N` pauses at step N;
`--analyze_only` measures the end-of-run gradient conflict of a finished run.

## Rebuild the paper's figures and tables

```bash
cd paper
python make_paper_assets.py                       # from results/*.csv
python make_paper_assets.py --kaggle PATH         # from a Kaggle output folder that contains runs/
latexmk -pdf main.tex
```

`results/step_budget_fid_runs.csv` marks in its `source` column which per-run values were logged directly and which
follow from a logged two-run mean.

## Notes

- The time-budget notebook embeds the earlier version of the training script that was used for that comparison
  (training stops after a fixed number of hours instead of a fixed number of steps).
- Training uses fp32 because T4 GPUs have no bfloat16. The JVP uses `torch.func.jvp`; attention is written out
  explicitly so that forward-mode differentiation works through it.
- FID uses the Inception weights of `pytorch-fid`; the Fréchet distance is computed in our own code, because the
  `pytorch-fid` helper fails with recent SciPy versions.

## Citation

```bibtex
@misc{zhong2026straighter,
  title  = {Straighter Pairs, Shorter Jumps: Coupling and Interval Curricula for Training MeanFlow on a Budget},
  author = {Jiling Zhong and Ayan Momin},
  year   = {2026},
  note   = {Troy University}
}
```

## License

MIT; see `LICENSE`.
