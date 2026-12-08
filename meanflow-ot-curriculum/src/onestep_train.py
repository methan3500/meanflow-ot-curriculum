# One-step generation on CIFAR-10: ablation of OT pairing and an interval curriculum on top of MeanFlow.
# Four arms share every setting (model, batch, optimizer, time sampler, loss weighting, number of steps):
#   meanflow       plain MeanFlow
#   ot             + minibatch optimal-transport pairing of noise and images
#   curriculum     + interval cap on t - r that grows from short to the full [0, 1] range
#   ot_curriculum  + both
# Budget is a fixed number of optimizer steps, so a faster or slower GPU cannot change the comparison.
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jvp


# ----------------------------------------------------------------------------- model
def time_embed(x, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=x.device, dtype=x.dtype) / half)
    args = (x * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout)
        self.n2 = nn.GroupNorm(32, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class Attn(nn.Module):
    # plain softmax attention (no fused kernels), so forward-mode AD (the JVP) works everywhere
    def __init__(self, c):
        super().__init__()
        self.n = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.out = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).unbind(1)
        w = torch.softmax(torch.einsum("bci,bcj->bij", q, k) / math.sqrt(C), dim=-1)
        h = torch.einsum("bij,bcj->bci", w, v).reshape(B, C, H, W)
        return x + self.out(h)


class UNet(nn.Module):
    """Small DDPM-style UNet. Inputs: z (B,3,32,32), r and t in [0,1] (B,). Output: average velocity u(z, r, t)."""

    def __init__(self, ch=128, mult=(1, 2, 2), nres=2, attn_res=(16,)):
        super().__init__()
        ed = ch * 4
        self.ch = ch
        self.emb = nn.Sequential(nn.Linear(2 * ch, ed), nn.SiLU(), nn.Linear(ed, ed))
        self.inp = nn.Conv2d(3, ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, c, res = [ch], ch, 32
        for i, m in enumerate(mult):
            for _ in range(nres):
                blk = nn.ModuleList([ResBlock(c, ch * m, ed)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.down.append(blk); chans.append(c)
            if i != len(mult) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c); res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, ed), Attn(c), ResBlock(c, c, ed)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mult))):
            for _ in range(nres + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), ch * m, ed)])
                c = ch * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.up.append(blk)
            if i != 0:
                self.up.append(nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)]))
                res *= 2
        self.outn = nn.GroupNorm(32, c)
        self.outc = nn.Conv2d(c, 3, 3, padding=1)
        nn.init.zeros_(self.outc.weight); nn.init.zeros_(self.outc.bias)

    def forward(self, z, r, t):
        emb = self.emb(torch.cat([time_embed(t, self.ch), time_embed(t - r, self.ch)], dim=1))
        h = self.inp(z); hs = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, emb)
                if len(blk) > 1: h = blk[1](h)
            else:
                h = blk[0](h)
            hs.append(h)
        h = self.mid[0](h, emb); h = self.mid[1](h); h = self.mid[2](h, emb)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, hs.pop()], dim=1), emb)
                if len(blk) > 1: h = blk[1](h)
            else:
                h = blk[1](blk[0](h))
        return self.outc(F.silu(self.outn(h)))


# ----------------------------------------------------------------------------- MeanFlow training pieces
def sample_t_r(B, device, a, frac):
    """MeanFlow's sampler: two logit-normal draws, sorted so r <= t; a share (1 - ratio) of rows get r = t
    (plain flow matching). The proposed arm caps the interval t - r at g_max, which grows over training."""
    s = torch.sigmoid(torch.randn(B, 2, device=device) * a.ln_std + a.ln_mean)
    t, r = s.max(dim=1).values, s.min(dim=1).values
    r = torch.where(torch.rand(B, device=device) < a.ratio_neq, r, t)
    if a.curriculum:
        g = a.gap_start + (1.0 - a.gap_start) * min(1.0, frac / a.curriculum_frac)
        r = torch.maximum(r, t - g)
    return t, r


def ot_pair(x, e):
    """Minibatch optimal-transport pairing: reorder the noise so the batch's total squared distance is minimal."""
    from scipy.optimize import linear_sum_assignment
    with torch.no_grad():
        cost = torch.cdist(x.flatten(1).float(), e.flatten(1).float()).pow(2).cpu().numpy()
    _, col = linear_sum_assignment(cost)
    return e[torch.as_tensor(col, device=e.device)]


def meanflow_loss(model, x, a, frac):
    B = x.shape[0]
    e = torch.randn_like(x)
    if a.ot:
        e = ot_pair(x, e)
    t, r = sample_t_r(B, x.device, a, frac)
    t4, r4 = t[:, None, None, None], r[:, None, None, None]
    z = (1 - t4) * x + t4 * e
    v = e - x
    # d/dt u(z_t, r, t) along the path: tangent (dz/dt, dr/dt, dt/dt) = (v, 0, 1). No gradient flows through it.
    with torch.no_grad():
        _, dudt = jvp(lambda zz, rr, tt: model(zz, rr, tt), (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
    u = model(z, r, t)
    u_tgt = v - (t4 - r4) * dudt  # MeanFlow identity: u = v - (t - r) du/dt
    err = (u - u_tgt).pow(2).mean(dim=(1, 2, 3))
    w = 1.0 / (err.detach() + a.adp_c) ** a.adp_p  # MeanFlow's adaptive loss weighting
    return (w * err).mean(), err.mean().detach()


def grad_conflict(model, data, a, frac, n_probe=1024, mb=64, gap_split=0.3, seed=1234):
    """Gradient conflict between the two parts of the MeanFlow loss, on rows with r < t:
        FM part:          ||u - v||^2
        consistency part: 2 (t - r) <u - v, sg(du/dt)>
    (their sum is the MeanFlow loss gradient up to a term with no gradient). Measured on a FIXED probe set: the same
    images, noise and (t, r) draws at every measurement, in every arm and every seed (own generator, so the training
    random stream is untouched). The probe follows the arm's own training distribution: OT pairing in the OT arms and
    the current interval cap in the curriculum arms. Gradients are summed over all n_probe samples before the cosine,
    separately for short (t - r <= gap_split) and long intervals."""
    dev = data.device
    g = torch.Generator(device=dev).manual_seed(seed)
    ps = [q for q in model.parameters() if q.requires_grad]
    acc = {k: [torch.zeros_like(q) for q in ps] for k in ("fm_s", "tc_s", "fm_l", "tc_l")}
    n_s = n_l = 0
    gap_sum = 0.0
    denom = float(n_probe * 3 * 32 * 32)
    for _ in range(0, n_probe, mb):
        idx = torch.randint(0, len(data), (mb,), device=dev, generator=g)
        x = data[idx].float() / 127.5 - 1.0
        e = torch.randn(x.shape, device=dev, generator=g)
        if a.ot:
            e = ot_pair(x, e)
        s_ = torch.sigmoid(torch.randn(mb, 2, device=dev, generator=g) * a.ln_std + a.ln_mean)
        t, r = s_.max(dim=1).values, s_.min(dim=1).values
        if a.curriculum:
            cap = a.gap_start + (1.0 - a.gap_start) * min(1.0, frac / a.curriculum_frac)
            r = torch.maximum(r, t - cap)
        t4, r4 = t[:, None, None, None], r[:, None, None, None]
        z = (1 - t4) * x + t4 * e
        v = e - x
        with torch.no_grad():
            _, dudt = jvp(lambda zz, rr, tt: model(zz, rr, tt), (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        u = model(z, r, t)
        long_ = (t - r) > gap_split
        n_l += int(long_.sum()); n_s += int((~long_).sum()); gap_sum += float((t - r).sum())
        for mask, kf, kt in ((~long_, "fm_s", "tc_s"), (long_, "fm_l", "tc_l")):
            if not bool(mask.any()):
                continue
            m = mask.to(x.dtype)[:, None, None, None]
            l_fm = ((u - v).pow(2) * m).sum() / denom
            l_tc = (2 * (t4 - r4) * (u - v) * dudt * m).sum() / denom
            for key, loss in ((kf, l_fm), (kt, l_tc)):
                gr = torch.autograd.grad(loss, ps, retain_graph=True)
                for buf, gi in zip(acc[key], gr):
                    buf.add_(gi)
        del u, dudt

    def cos_norms(f, c):
        dot = sum((x1 * x2).sum() for x1, x2 in zip(f, c))
        nf = torch.sqrt(sum(x1.pow(2).sum() for x1 in f)); nc = torch.sqrt(sum(x2.pow(2).sum() for x2 in c))
        return (dot / (nf * nc + 1e-30)).item(), nf.item(), nc.item()

    out = {"n_probe": n_probe, "n_short": n_s, "n_long": n_l, "mean_gap": gap_sum / n_probe}
    fm_all = [x1 + x2 for x1, x2 in zip(acc["fm_s"], acc["fm_l"])]
    tc_all = [x1 + x2 for x1, x2 in zip(acc["tc_s"], acc["tc_l"])]
    out["cos"], out["g_fm"], out["g_tc"] = cos_norms(fm_all, tc_all)
    out["ratio_tc_fm"] = out["g_tc"] / max(out["g_fm"], 1e-30)
    for tag, n_, kf, kt in (("short", n_s, "fm_s", "tc_s"), ("long", n_l, "fm_l", "tc_l")):
        if n_ > 0:
            c, nf, nc = cos_norms(acc[kf], acc[kt])
            out[f"cos_{tag}"], out[f"ratio_{tag}"] = c, nc / max(nf, 1e-30)
        else:
            out[f"cos_{tag}"] = out[f"ratio_{tag}"] = None
    return out


@torch.no_grad()
def sample(model, n, bs, device, steps=1, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    out = []
    for i in range(0, n, bs):
        b = min(bs, n - i)
        z = torch.randn(b, 3, 32, 32, device=device, generator=g)
        ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
        for k in range(steps):
            t = torch.full((b,), ts[k].item(), device=device); r = torch.full((b,), ts[k + 1].item(), device=device)
            z = z - (t - r)[:, None, None, None] * model(z, r, t)
        out.append(((z.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu())
    return torch.cat(out)


# ----------------------------------------------------------------------------- data and FID
def load_cifar(a, device):
    """CIFAR-10 training set as uint8 (50000, 3, 32, 32). Uses a cached .npy if one exists (this run's folder or a
    previous session's output added as input), else torchvision's download, else a CIFAR-10 python folder in /kaggle/input."""
    if a.fake_data:
        return torch.randint(0, 256, (512, 3, 32, 32), dtype=torch.uint8, device=device)
    import glob, pickle
    arr = None
    cands = [a.cifar_npy] + sorted(glob.glob(os.path.join(a.input_root, "**", os.path.basename(a.cifar_npy)), recursive=True))
    for c in cands:
        if os.path.exists(c):
            try:
                arr = np.load(c)
                if arr.shape == (50000, 32, 32, 3) and arr.dtype == np.uint8:
                    print(f"CIFAR-10 from {c}", flush=True); break
            except Exception:
                pass
            arr = None
    if arr is None:
        try:
            import torchvision
            arr = torchvision.datasets.CIFAR10(a.data_dir, train=True, download=True).data
        except Exception as ex:
            print(f"torchvision download failed ({ex}); looking for a CIFAR-10 folder under {a.input_root}", flush=True)
            hits = sorted(glob.glob(os.path.join(a.input_root, "**", "data_batch_1"), recursive=True))
            if not hits:
                raise RuntimeError("No CIFAR-10. Turn Internet on, or Add Input -> a 'CIFAR-10 python' dataset "
                                   "(folder with data_batch_1 ... data_batch_5).")
            root = os.path.dirname(hits[0])
            parts = [pickle.load(open(os.path.join(root, f"data_batch_{i}"), "rb"), encoding="latin1")["data"] for i in range(1, 6)]
            arr = np.concatenate(parts).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        arr = np.ascontiguousarray(arr)
    assert arr.shape == (50000, 32, 32, 3), arr.shape
    if not os.path.exists(a.cifar_npy):
        np.save(a.cifar_npy, arr)  # cached for the quick check, the runs and later sessions
    return torch.as_tensor(arr).permute(0, 3, 1, 2).contiguous().to(device)


class FID:
    def __init__(self, device, stats_path, real_u8=None):
        from pytorch_fid.inception import InceptionV3
        self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        self.device = device
        if os.path.exists(stats_path):
            s = np.load(stats_path); self.mu, self.sig = s["mu"], s["sigma"]
        else:
            assert real_u8 is not None and len(real_u8) == 50000, "FID reference stats need the 50k training images"
            self.mu, self.sig = self.stats(real_u8)
            np.savez(stats_path, mu=self.mu, sigma=self.sig)

    @torch.no_grad()
    def acts(self, u8, bs=200):
        out = []
        for i in range(0, len(u8), bs):
            x = u8[i:i + bs].to(self.device).float() / 255.0
            out.append(self.net(x)[0].squeeze(-1).squeeze(-1).double().cpu())
        return torch.cat(out).numpy()

    def stats(self, u8):
        f = self.acts(u8)
        return f.mean(0), np.cov(f, rowvar=False)

    def __call__(self, u8):
        # Frechet distance written out here: pytorch-fid's own helper breaks on recent SciPy (sqrtm lost `disp`)
        from scipy import linalg
        mu, sig = self.stats(u8)
        diff = mu - self.mu
        covmean = linalg.sqrtm(sig.dot(self.sig))
        if isinstance(covmean, tuple):
            covmean = covmean[0]
        if not np.isfinite(covmean).all():
            off = np.eye(sig.shape[0]) * 1e-6
            covmean = linalg.sqrtm((sig + off).dot(self.sig + off))
            covmean = covmean[0] if isinstance(covmean, tuple) else covmean
        return float(diff.dot(diff) + np.trace(sig) + np.trace(self.sig) - 2 * np.trace(covmean.real))


def save_grid(u8, path, nrow=8):
    from PIL import Image
    u8 = u8[: nrow * nrow].permute(0, 2, 3, 1).numpy()
    rows = [np.concatenate(list(u8[i * nrow:(i + 1) * nrow]), axis=1) for i in range(len(u8) // nrow)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # a session that ends mid-write never leaves a broken checkpoint


# ----------------------------------------------------------------------------- main
ARMS = {"meanflow": (False, False), "ot": (True, False), "curriculum": (False, True), "ot_curriculum": (True, True)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=list(ARMS), default="meanflow")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs")
    p.add_argument("--run_name", default=None, help="default: <arm>_s<seed>")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--cifar_npy", default="cifar10_train_uint8.npy")
    p.add_argument("--input_root", default="/kaggle/input")
    p.add_argument("--fid_stats", default="cifar10_train_fid_stats.npz")
    p.add_argument("--total_steps", type=int, default=9000)
    p.add_argument("--eval_every_steps", type=int, default=1500)
    p.add_argument("--eval_n", type=int, default=10000)
    p.add_argument("--final_n", type=int, default=50000)
    p.add_argument("--ckpt_minutes", type=float, default=20)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.9995)
    p.add_argument("--ch", type=int, default=96)
    p.add_argument("--ln_mean", type=float, default=-0.4)
    p.add_argument("--ln_std", type=float, default=1.0)
    p.add_argument("--ratio_neq", type=float, default=0.25, help="share of the batch with r != t")
    p.add_argument("--adp_p", type=float, default=0.75)
    p.add_argument("--adp_c", type=float, default=1e-3)
    p.add_argument("--gap_start", type=float, default=0.05)
    p.add_argument("--curriculum_frac", type=float, default=0.4, help="share of the steps over which the gap cap reaches 1")
    p.add_argument("--diag_every", type=int, default=500, help="steps between gradient-conflict measurements (0 = off)")
    p.add_argument("--diag_probe", type=int, default=1024, help="probe samples per measurement (fixed set)")
    p.add_argument("--final_probe", type=int, default=4096, help="probe samples for the end-of-run measurement on the EMA")
    p.add_argument("--analyze_only", action="store_true", help="measure the end-of-run gradient conflict of a finished run")
    p.add_argument("--deadline", type=float, default=None, help="unix time when the Kaggle session ends")
    p.add_argument("--stop_after_steps", type=int, default=None, help="pause (save and exit) once this step is reached; for testing resume")
    p.add_argument("--final_reserve_min", type=float, default=30, help="minutes kept before the deadline for the final evaluation")
    p.add_argument("--fake_data", action="store_true", help="random images, for smoke tests")
    p.add_argument("--no_fid", action="store_true")
    p.add_argument("--prepare_only", action="store_true", help="cache CIFAR-10 and the FID reference stats, then exit")
    a = p.parse_args()
    a.ot, a.curriculum = ARMS[a.arm]
    name = a.run_name or f"{a.arm}_s{a.seed}"
    tag = f"[{name}]"

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    data = load_cifar(a, dev)
    fid = None if (a.no_fid or a.analyze_only) else FID(dev, a.fid_stats, None if a.fake_data else data)
    if a.prepare_only:
        print("prepared data and FID stats", flush=True); return

    out = os.path.join(a.out, name); os.makedirs(out, exist_ok=True)
    if a.analyze_only:
        fj = os.path.join(out, "final.json"); ck = os.path.join(out, "ckpt.pt")
        if not (os.path.exists(fj) and os.path.exists(ck)):
            print(f"{tag} not finished, nothing to analyze", flush=True); return
        try:
            s = torch.load(ck, map_location="cpu", weights_only=False)
        except TypeError:
            s = torch.load(ck, map_location="cpu")
        net = UNet(ch=a.ch).to(dev); net.load_state_dict(s["ema"]); net.eval()
        res = json.load(open(fj))
        res["final_conflict"] = grad_conflict(net, data, a, 1.0, n_probe=a.final_probe)
        json.dump(res, open(fj, "w"), indent=1)
        print(f"{tag} final-EMA conflict {res['final_conflict']}", flush=True); return
    if os.path.exists(os.path.join(out, "final.json")):
        print(f"{tag} already finished, nothing to do", flush=True); return
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=1)

    model = UNet(ch=a.ch).to(dev)
    ema = UNet(ch=a.ch).to(dev); ema.load_state_dict(model.state_dict()); ema.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    print(f"{tag} params {sum(q.numel() for q in model.parameters()) / 1e6:.1f}M device {dev} "
          f"ot={a.ot} curriculum={a.curriculum}", flush=True)

    step, train_time = 0, 0.0
    ck = os.path.join(out, "ckpt.pt")
    if os.path.exists(ck):  # resume a run that a previous session stopped
        try:
            s = torch.load(ck, map_location="cpu", weights_only=False)
        except TypeError:
            s = torch.load(ck, map_location="cpu")
        if "model" not in s or "opt" not in s:
            raise SystemExit(f"{tag} {ck} holds only final EMA weights but final.json is missing; delete the folder to rerun")
        model.load_state_dict(s["model"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        step, train_time = s["step"], s["train_time"]
        torch.set_rng_state(s["rng_cpu"].cpu().to(torch.uint8))
        if dev.type == "cuda" and s.get("rng_cuda") is not None:
            try:
                torch.cuda.set_rng_state(s["rng_cuda"].cpu().to(torch.uint8))
            except Exception:
                pass
        del s
        print(f"{tag} resumed at step {step}", flush=True)

    def save_ckpt():
        atomic_save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                     "train_time": train_time, "rng_cpu": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None}, ck)
        json.dump({"step": step, "total_steps": a.total_steps}, open(os.path.join(out, "progress.json"), "w"))

    log = open(os.path.join(out, "log.jsonl"), "a"); fidlog = open(os.path.join(out, "fid.jsonl"), "a")
    diaglog = open(os.path.join(out, "diag.jsonl"), "a")
    bad_steps, step0, stop_reason = 0, step, "steps"
    last_ck, t0, loss_acc, mse_acc, n_acc = time.time(), time.time(), 0.0, 0.0, 0

    def evaluate(n, kind):
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        ema.eval()
        res = {"step": step, "train_hours": train_time / 3600, "tag": kind}
        for k in ([1, 2] if kind == "final" else [1]):
            imgs = sample(ema, n, 500, dev, steps=k, seed=123)
            save_grid(imgs, os.path.join(out, f"samples_{kind}_{k}step.png"))
            if fid is not None:
                res[f"fid{n // 1000}k_{k}step"] = fid(imgs)
        fidlog.write(json.dumps(res) + "\n"); fidlog.flush()
        print(f"{tag} EVAL {res}", flush=True)
        return res

    model.train()
    t_first = train_time
    while step < a.total_steps:
        if a.deadline is not None and time.time() > a.deadline - a.final_reserve_min * 60:
            stop_reason = "deadline"; break
        if a.stop_after_steps is not None and step >= a.stop_after_steps:
            stop_reason = "deadline"; break
        tic = time.time()
        frac = step / a.total_steps
        idx = torch.randint(0, len(data), (a.batch,), device=dev)
        x = data[idx].float() / 127.5 - 1.0
        flip = torch.rand(a.batch, device=dev) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        loss, mse = meanflow_loss(model, x, a, frac)
        if not torch.isfinite(loss):
            bad_steps += 1; opt.zero_grad(set_to_none=True)
            print(f"{tag} non-finite loss at step {step}, skipped ({bad_steps} in a row)", flush=True)
            if bad_steps >= 50:
                stop_reason = "diverged"; break
            continue
        bad_steps = 0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for gp in opt.param_groups:
            gp["lr"] = a.lr * min(1.0, (step + 1) / a.warmup)
        opt.step()
        d = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        step += 1; train_time += time.time() - tic
        loss_acc += loss.item(); mse_acc += mse.item(); n_acc += 1
        if step - step0 == 200:
            rate = 200 / max(train_time - t_first, 1e-9)
            print(f"{tag} speed {rate:.2f} steps/s -> about {(a.total_steps - step) / rate / 3600:.2f} h of training left", flush=True)
        if a.diag_every and step % a.diag_every == 0:
            d_ = grad_conflict(model, data, a, step / a.total_steps, n_probe=a.diag_probe)
            d_.update(step=step, train_hours=train_time / 3600, probe="fixed_v2")
            diaglog.write(json.dumps(d_) + "\n"); diaglog.flush()
            opt.zero_grad(set_to_none=True)
        if step % 200 == 0:
            log.write(json.dumps({"step": step, "train_hours": train_time / 3600, "loss": loss_acc / n_acc, "mse": mse_acc / n_acc}) + "\n"); log.flush()
            print(f"{tag} step {step}/{a.total_steps} loss {loss_acc / n_acc:.4f} mse {mse_acc / n_acc:.4f}", flush=True)
            loss_acc = mse_acc = 0.0; n_acc = 0
        if a.eval_every_steps and step % a.eval_every_steps == 0 and step < a.total_steps:
            evaluate(a.eval_n, f"step{step}"); model.train()
        if time.time() - last_ck > a.ckpt_minutes * 60:
            save_ckpt(); last_ck = time.time()

    save_ckpt()
    if stop_reason == "deadline":
        print(f"{tag} PAUSED at step {step}/{a.total_steps}: the session is ending. The next session resumes it.", flush=True)
        return
    res = evaluate(a.final_n if not a.fake_data else 64, "final")
    res.update(arm=a.arm, seed=a.seed, ot=a.ot, curriculum=a.curriculum, train_hours_total=train_time / 3600,
               stop_reason=stop_reason)
    try:
        ema.requires_grad_(True)
        res["final_conflict"] = grad_conflict(ema, data, a, 1.0, n_probe=a.final_probe)
    except Exception as ex:
        print(f"{tag} end-of-run conflict measurement failed: {ex}", flush=True)
    finally:
        ema.requires_grad_(False)
    json.dump(res, open(os.path.join(out, "final.json"), "w"), indent=1)
    atomic_save({"ema": ema.state_dict(), "step": step, "config": vars(a)}, ck)  # finished: keep only the EMA weights
    print(f"{tag} DONE", flush=True)


if __name__ == "__main__":
    main()
