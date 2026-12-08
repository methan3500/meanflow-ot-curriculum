"""Rebuild the paper's figures and tables.

    python make_paper_assets.py                   # numbers in ../results/ (copied from the Kaggle logs)
    python make_paper_assets.py --kaggle PATH     # PATH = a Kaggle output folder that holds runs/

Writes figures/fig1_results.pdf, figures/fig2_gaussian.pdf, figures/fig3_gradients.pdf,
tables/results.tex, tables/gradients.tex, tables/mc_check.tex and tables/macros.tex.
main.tex \\input-s the tables and macros, so re-running this script and recompiling updates every number.
Needs matplotlib, numpy and pandas.
"""
import argparse, glob, json, os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ARMS = ["meanflow", "ot", "curriculum", "ot_curriculum"]
NAMES = {"meanflow": "MeanFlow", "ot": "+OT", "curriculum": "+Curriculum", "ot_curriculum": "+Both"}
TEX = {"meanflow": "MeanFlow", "ot": "+ OT pairing", "curriculum": "+ interval curriculum", "ot_curriculum": "+ both"}
C = {"meanflow": "#6b6b6b", "ot": "#2f78c4", "curriculum": "#d08a14", "ot_curriculum": "#b2182b"}
GREY = "0.45"


def style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "xtick.direction": "out",
        "ytick.direction": "out", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.7})


def letter(ax, s, dx=-0.2):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


# ------------------------------------------------------------------ data
def load(kaggle):
    d = HERE.parent / "results"
    curve = pd.read_csv(d / "time_budget_fid10k_curve.csv")
    tb = pd.read_csv(d / "time_budget_final.csv")
    if kaggle is None:
        runs = pd.read_csv(d / "step_budget_fid_runs.csv")
        gs = pd.read_csv(d / "end_of_run_gradients_summary.csv")
        # with two runs per arm the two values are mean -/+ sd/sqrt(2); which run each belongs to is not needed here
        g = []
        for _, r in gs.iterrows():
            for sign in (-1, 1):
                g.append({"arm": r.arm, **{k: r[f"{k}_mean"] + sign * r[f"{k}_sd"] / np.sqrt(2)
                                         for k in ["cos", "cos_long", "ratio"]}})
        return curve, tb, runs, pd.DataFrame(g)
    rows, grows = [], []
    for f in sorted(glob.glob(os.path.join(kaggle, "**", "runs", "*", "final.json"), recursive=True)):
        r = json.load(open(f))
        rows.append({"arm": r["arm"], "seed": r["seed"], "fid50k_1step": r.get("fid50k_1step"),
                     "fid50k_2step": r.get("fid50k_2step"), "source": "final.json"})
        c = r.get("final_conflict")
        if c:
            grows.append({"arm": r["arm"], "seed": r["seed"], "cos": c["cos"], "cos_long": c.get("cos_long"),
                          "ratio": c["ratio_tc_fm"]})
    runs = pd.DataFrame(rows).drop_duplicates(["arm", "seed"], keep="last")
    runs.to_csv(d / "step_budget_fid_runs_kaggle.csv", index=False)
    return curve, tb, runs, pd.DataFrame(grows)


# ------------------------------------------------------------------ figure 1: main results
def fig1(curve, runs):
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.05), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    rng = np.random.default_rng(3)
    y = np.arange(len(ARMS))[::-1]
    for ax, col, title in [(axs[0], "fid50k_1step", "One step, 9k steps"),
                           (axs[1], "fid50k_2step", "Two steps, 9k steps")]:
        for yi, arm in zip(y, ARMS):
            v = runs.loc[runs.arm == arm, col].dropna().values
            m = v.mean()
            ax.scatter(v, yi + rng.uniform(-0.13, 0.13, len(v)), s=14, color=C[arm], alpha=0.55, lw=0, zorder=2)
            ax.plot([m, m], [yi - 0.28, yi + 0.28], color=C[arm], lw=2.2, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([NAMES[a] for a in ARMS]); ax.set_ylim(-0.6, 3.6)
        ax.set_title(title)
        lo, hi = runs[col].min(), runs[col].max(); pad = 0.08 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_xlabel(("one" if "1step" in col else "two") + "-step FID-50k  (lower = better)")
        base = runs.loc[runs.arm == "meanflow", col].mean()
        ax.axvline(base, color="0.82", lw=0.8, zorder=1)
    axs[1].set_yticklabels([])
    ax = axs[2]
    for arm, lab in [("meanflow", "MeanFlow"), ("ot_curriculum", "+Both")]:
        d = curve[curve.arm == arm]
        ax.plot(d.hours, d.fid10k_1step, marker="o", ms=3, lw=1.3, color=C[arm])
        ax.text(d.hours.values[-1] + 0.25, d.fid10k_1step.values[-1], lab, color=C[arm], va="center", fontsize=7)
    ax.set_xlabel("training hours (one T4 GPU)"); ax.set_ylabel("one-step FID-10k")
    ax.set_xticks([1.5, 3, 4.5, 6, 7.5, 9]); ax.set_xlim(0.9, 11.2); ax.margins(y=0.08)
    ax.set_title("Fixed time budget, one run each")
    for a_, l_, dx in zip(axs, "abc", [-0.42, -0.1, -0.28]):
        letter(a_, l_, dx)
    fig.tight_layout(w_pad=0.9)
    return fig


# ------------------------------------------------------------------ figure 2: Gaussian example
def s2(t, sig):
    return (1 - t) ** 2 * sig ** 2 + t ** 2


def var_v(t, sig):
    return sig ** 2 / s2(t, sig)


def var_target_exact(r, t, sig):
    """Variance of the MeanFlow target given z_t, at the exact average velocity, independent coupling."""
    return sig ** 2 * s2(r, sig) / s2(t, sig) ** 2


def monte_carlo(n=4_000_000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for sig in [0.5, 1.0, 2.0]:
        for t in [0.1, 0.5, 0.9]:
            x = rng.normal(0, sig, n); e = rng.normal(0, 1, n)
            z = (1 - t) * x + t * e; v = e - x
            beta = np.dot(v, z) / np.dot(z, z)  # E[v | z] is linear in z for Gaussians
            mc = float(np.var(v - beta * z))
            rows.append({"sigma": sig, "t": t, "formula": var_v(t, sig), "mc": mc,
                         "rel_err_pct": 100 * abs(mc - var_v(t, sig)) / var_v(t, sig)})
    return pd.DataFrame(rows)


def monte_carlo_iv(n=2_000_000, seed=1):
    """Check Proposition 1(iv): variance of the MeanFlow target at the exact average velocity."""
    rng = np.random.default_rng(seed)
    errs = []
    for sig in [0.5, 1.0, 2.0]:
        for t, r in [(0.5, 0.0), (0.9, 0.3), (0.3, 0.1)]:
            x = rng.normal(0, sig, n); e = rng.normal(0, 1, n)
            z = (1 - t) * x + t * e; v = e - x
            st, sr = np.sqrt(s2(t, sig)), np.sqrt(s2(r, sig))
            dzu = (1 - sr / st) / (t - r)
            u = lambda zz, tt: zz * (1 - sr / np.sqrt(s2(tt, sig))) / (tt - r)
            dtu = (u(z, t + 1e-5) - u(z, t - 1e-5)) / 2e-5
            tgt = v - (t - r) * (dzu * v + dtu)
            res = tgt - np.dot(tgt, z) / np.dot(z, z) * z
            pred = var_target_exact(r, t, sig)
            errs.append(100 * abs(res.var() - pred) / pred)
    return max(errs)


def fig2(mc):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.15, 1.8))
    t = np.linspace(0.005, 0.995, 300)
    cols = {0.5: "#1b7837", 1.0: "#5e3c99", 2.0: "#e08214"}
    for sig, c in cols.items():
        a1.plot(t, var_v(t, sig), color=c, lw=1.2, label=f"$\\sigma$={sig:g}")
        m = mc[mc.sigma == sig]
        a1.scatter(m.t, m.mc, s=9, color=c, zorder=3, lw=0)
    a1.plot(t, 0 * t, color="k", lw=1.2, ls="--", label="OT, any $\\sigma$")
    h, l = a1.get_legend_handles_labels()
    a1.legend(h[::-1], l[::-1], loc="upper left", fontsize=6.5, handlelength=1.4, labelspacing=0.2, borderaxespad=0.1)
    a1.set_xlabel("$t$"); a1.set_ylabel("Var($v\\mid z_t$)"); a1.set_ylim(-0.3, 7.6)
    a1.set_title("Flow-matching noise")
    sig = 0.5
    for tt, c in [(0.3, "#9ecae1"), (0.6, "#4292c6"), (0.9, "#08519c")]:
        r = np.linspace(0, tt, 200)
        a2.plot(tt - r, var_target_exact(r, tt, sig), color=c, lw=1.2)
        a2.text(tt + 0.02, var_target_exact(0, tt, sig), f"$t$={tt:g}", color=c, fontsize=7, va="center")
    a2.set_xlabel("interval length $t-r$"); a2.set_ylabel("Var(target$\\,|\\,z_t$)")
    a2.set_xlim(0, 1.12); a2.set_ylim(0, None)
    a2.set_title("MeanFlow target, $\\sigma$=0.5")
    letter(a1, "a", -0.36); letter(a2, "b", -0.36)
    fig.tight_layout(w_pad=0.6)
    return fig


# ------------------------------------------------------------------ figure 3: end-of-run gradient cosine
def fig3(grads):
    fig, axs = plt.subplots(1, 2, figsize=(3.1, 1.6), sharey=True)
    y = np.arange(len(ARMS))[::-1]
    for ax, col, title in [(axs[0], "cos", "All intervals"), (axs[1], "cos_long", "Long intervals ($t-r>0.3$)")]:
        for yi, arm in zip(y, ARMS):
            v = grads.loc[grads.arm == arm, col].dropna().values
            ax.scatter(v, np.full(len(v), yi), s=14, color=C[arm], alpha=0.6, lw=0, zorder=2)
            ax.plot([v.mean()] * 2, [yi - 0.28, yi + 0.28], color=C[arm], lw=2.2, zorder=3)
        ax.axvline(0, color="0.75", lw=0.8)
        ax.set_xlim(-1, 0.4); ax.set_xticks([-1, -0.5, 0])
        ax.set_title(title); ax.set_xlabel("cosine")
    axs[0].set_yticks(y); axs[0].set_yticklabels([NAMES[a] for a in ARMS]); axs[0].set_ylim(-0.6, 3.6)
    fig.tight_layout(w_pad=0.6)
    return fig


# ------------------------------------------------------------------ tables and macros
def pm(v, d=1):
    v = pd.Series(v).dropna()
    if not len(v):
        return "--"
    s = f"{v.mean():.{d}f}" if len(v) == 1 else f"{v.mean():.{d}f} $\\pm$ {v.std():.{d}f}"
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def tables(runs, grads, mc, tb):
    out = HERE / "tables"; out.mkdir(exist_ok=True)
    best1 = runs.groupby("arm").fid50k_1step.mean().idxmin(); best2 = runs.groupby("arm").fid50k_2step.mean().idxmin()
    lines = []
    for arm in ARMS:
        sub = runs[runs.arm == arm]
        c1, c2 = pm(sub.fid50k_1step), pm(sub.fid50k_2step)
        if arm == best1: c1 = "\\textbf{" + c1.split(" ")[0] + "}" + c1[len(c1.split(" ")[0]):]
        if arm == best2: c2 = "\\textbf{" + c2.split(" ")[0] + "}" + c2[len(c2.split(" ")[0]):]
        ot, cur = {"meanflow": ("", ""), "ot": ("\\checkmark", ""), "curriculum": ("", "\\checkmark"),
                   "ot_curriculum": ("\\checkmark", "\\checkmark")}[arm]
        lines.append(f"{NAMES[arm]} & {ot} & {cur} & {c1} & {c2} & {len(sub)} \\\\")
    (out / "results.tex").write_text(
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        "Arm & OT & Curr. & 1-step FID & 2-step FID & $n$ \\\\\n\\midrule\n" + "\n".join(lines) +
        "\n\\bottomrule\n\\end{tabular}\n")
    g_lines = []
    for arm in ARMS:
        sub = grads[grads.arm == arm]
        g_lines.append(f"{NAMES[arm]} & {pm(sub.cos, 2)} & {pm(sub.cos_long, 2)} & {pm(sub.ratio, 2)} \\\\")
    (out / "gradients.tex").write_text(
        "\\begin{tabular}{lccc}\n\\toprule\n"
        "Arm & cosine & cosine, $t-r>0.3$ & norm ratio \\\\\n\\midrule\n" + "\n".join(g_lines) +
        "\n\\bottomrule\n\\end{tabular}\n")
    mc_lines = [f"{r.sigma:g} & {r.t:g} & {r.formula:.4f} & {r.mc:.4f} & {r.rel_err_pct:.2f} \\\\" for r in mc.itertuples()]
    (out / "mc_check.tex").write_text(
        "\\begin{tabular}{ccccc}\n\\toprule\n$\\sigma$ & $t$ & Eq.~(i) & Monte Carlo & error (\\%) \\\\\n\\midrule\n" +
        "\n".join(mc_lines) + "\n\\bottomrule\n\\end{tabular}\n")

    m = runs.groupby("arm")[["fid50k_1step", "fid50k_2step"]].mean()
    s = runs.groupby("arm")[["fid50k_1step", "fid50k_2step"]].std()
    tag = {"meanflow": "MF", "ot": "OT", "curriculum": "Cur", "ot_curriculum": "Both"}
    mac = {"NRuns": int(runs.groupby("arm").size().min()),
           "NRunsWord": {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(int(runs.groupby("arm").size().min()), str(int(runs.groupby("arm").size().min())))}
    for arm in ARMS:
        for col, k in [("fid50k_1step", "One"), ("fid50k_2step", "Two")]:
            mac[f"Fid{k}{tag[arm]}"] = f"{m.loc[arm, col]:.1f}"
            mac[f"Sd{k}{tag[arm]}"] = f"{s.loc[arm, col]:.1f}"
            vals = runs.loc[runs.arm == arm, col]
            mac[f"Min{k}{tag[arm]}"] = f"{vals.min():.1f}"; mac[f"Max{k}{tag[arm]}"] = f"{vals.max():.1f}"
    # paired differences from MeanFlow on runs that share a seed
    base = runs[runs.arm == "meanflow"].set_index("seed")
    for arm in ARMS[1:]:
        sub = runs[runs.arm == arm].set_index("seed"); common = sorted(set(sub.index) & set(base.index))
        for col, k in [("fid50k_1step", "One"), ("fid50k_2step", "Two")]:
            dlt = (sub.loc[common, col] - base.loc[common, col]).dropna()
            mac[f"Pair{k}{tag[arm]}"] = f"{dlt.mean():+.1f}".replace("-", "$-$") if len(dlt) else "--"
            mac[f"PairN{tag[arm]}"] = str(len(dlt))
            mac[f"PairAll{k}{tag[arm]}"] = "yes" if len(dlt) and (dlt < 0).all() else "no"
    gm = grads.groupby("arm")[["cos", "cos_long", "ratio"]].mean()
    for arm in ARMS:
        mac[f"Cos{tag[arm]}"] = f"{gm.loc[arm, 'cos']:.2f}".replace("-", "$-$")
        mac[f"CosLong{tag[arm]}"] = f"{gm.loc[arm, 'cos_long']:.2f}".replace("-", "$-$")
        mac[f"Ratio{tag[arm]}"] = f"{gm.loc[arm, 'ratio']:.1f}"
    mac["NegCosRuns"] = str(int((grads.cos < 0).sum())); mac["AllCosRuns"] = str(int(grads.cos.notna().sum()))
    mac["RatioMin"] = f"{grads.ratio.min():.1f}"; mac["RatioMax"] = f"{grads.ratio.max():.1f}"
    mac["MCMaxErr"] = f"{mc.rel_err_pct.max():.2f}"
    mac["MCivMaxErr"] = f"{monte_carlo_iv():.2f}"
    tbm = tb.set_index("arm")
    for arm in ["meanflow", "ot_curriculum"]:
        mac[f"TB{tag[arm]}One"] = f"{tbm.loc[arm, 'fid50k_1step']:.1f}"; mac[f"TB{tag[arm]}Two"] = f"{tbm.loc[arm, 'fid50k_2step']:.1f}"
        mac[f"TB{tag[arm]}Steps"] = f"{int(tbm.loc[arm, 'steps']):,}".replace(",", "{,}")
    (out / "macros.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()) + "\n")
    return mac


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kaggle", default=None, help="Kaggle output folder with runs/ (default: ../results/)")
    a = p.parse_args()
    style()
    curve, tb, runs, grads = load(a.kaggle)
    mc = monte_carlo()
    (HERE / "figures").mkdir(exist_ok=True)
    for name, f in [("fig1_results", fig1(curve, runs)), ("fig2_gaussian", fig2(mc)), ("fig3_gradients", fig3(grads))]:
        f.savefig(HERE / "figures" / f"{name}.pdf"); plt.close(f)
    mac = tables(runs, grads, mc, tb)
    print(f"wrote figures/ and tables/: {len(runs)} runs, {runs.groupby('arm').size().to_dict()} per arm; "
          f"Monte Carlo max error {mac['MCMaxErr']}%")


if __name__ == "__main__":
    main()
