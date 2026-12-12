#!/usr/bin/env python3
"""
Random-hyperdiagonal statistics for the M-dimensional dot-matrix (orthotope).

Regenerates the corrected Table 1 and Figs. 5-11 of
"Quantum Common Substring Detection over Multiple Strings" (K. Prousalis et al.).

What is measured
----------------
For M independent random strings S_1..S_M of length l over an alphabet of size
sigma (symbol probabilities p_1..p_sigma), the orthotope has a dot at
x = (i_1,...,i_M) iff S_1[i_1] = S_2[i_2] = ... = S_M[i_M].

A hyperdiagonal run of length k is a set of k consecutive dots
x, x+1, ..., x+(k-1)1 along the main-diagonal direction 1 = (1,...,1).

    K_max = length of the longest such run anywhere in the full l^M orthotope
            (0 if the orthotope has no dots).

Each replicate draws fresh random strings and records K_max and the number of
dots. Table 1 reports, per (M, sigma), the mean, s.d., standard error, median,
95th/99th percentiles and maximum of K_max over R replicates.

Algorithm (exact, sparse)
-------------------------
Only dots are enumerated (per symbol, as a Cartesian product of the position
lists), never the empty cells. Each dot is encoded as

    code = key * (l + 1) + i_1,   key = mixed-radix encoding of (i_j - i_1)_{j>=2}

so that dots on the same hyperdiagonal share `key` and consecutive dots on it
have consecutive codes (the (l+1) radix leaves a gap between diagonals).
After sorting, K_max is the longest streak of codes differing by 1.
Dots are processed in chunks of the offset i_2 - i_1; a hyperdiagonal never
spans two chunks, so memory stays bounded and the result is exact.

Analytic approximations reported alongside
------------------------------------------
* eq12_printed   : Eq. (12) as printed, log(l^M * l) / -log(p_M)
* eq12_corrected : Eq. (12) without the spurious l_max factor, log(l^M) / -log(p_M)
* poisson        : declumped Poisson approximation,
                   E[K_max] = sum_{k>=1} [1 - exp(-lambda_k)],
                   lambda_k = p^k [ (l-k)^M (1-p) + (l-k+1)^M - (l-k)^M ],
  with p = p_M = sum_i p_i^M (the probability that a cell holds a dot).
  lambda_k is the expected number of maximal runs of length >= k (starts that
  are either on the lower boundary or preceded by an empty cell).
  The approximation treats runs as independent. Runs that share string
  positions are positively correlated, so it OVERESTIMATES E[K_max] when the
  alphabet is strongly biased, and slightly when M is large and lambda_k ~ 1
  (e.g. M = 5, sigma = 20). The simulation is the reference; the formula is
  shown only for comparison with Eq. (12).

Usage
-----
    python random_hyperdiagonals.py                  # full run (Table 1 + Figs 5-9)
    python random_hyperdiagonals.py --quick          # fast smoke test (few replicates)
    python random_hyperdiagonals.py --only table1 fig9 --workers 8
    python random_hyperdiagonals.py --l 128 --reps-scale 2

Outputs go to ./out/ : table1.csv, table1.md, table1.tex, fig5.pdf/png ... fig11.pdf/png,
and raw replicate data (raw_*.csv) so every number can be audited.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------
# Configuration (edit here to match the manuscript)
# --------------------------------------------------------------------------
DEFAULT_L = 128                    # string length used for Table 1, Figs 5, 6, 8
TABLE1_M = (2, 3, 4, 5)
TABLE1_SIGMA = (4, 20, 26)
TABLE1_REPS = {2: 1000, 3: 500, 4: 200, 5: 100}   # replicates per M

FIG5_SIGMA = (2, 4, 8, 16, 32)     # M = 2
FIG5_REPS = 500
FIG7_SIM_L = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)  # simulated points (M=2)
FIG7_SIM_REPS = 200
FIG9_L = (64, 1000, 10000)
FIG9_M = (2, 3, 4, 5, 6)
FIG9_REPS = 100
FIG8_M = 3
FIG8_REPS = 300
FIG8_DISTS = {                      # normalised symbol distributions
    4: {"Uniform": [0.25] * 4,
        "Mildly biased (0.40, 0.20, 0.20, 0.20)": [0.40, 0.20, 0.20, 0.20],
        "Strongly biased (0.70, 0.10, 0.10, 0.10)": [0.70, 0.10, 0.10, 0.10]},
    20: {"Uniform": [0.05] * 20,
         "Mildly biased (0.10, 0.90/19, ...)": [0.10] + [0.90 / 19] * 19,
         "Strongly biased (0.40, 0.60/19, ...)": [0.40] + [0.60 / 19] * 19},
}

FIG10_M = (2, 3, 4, 5)             # uses the Table 1 runs (same l, same replicates)
FIG10_ALPHA = 0.05
FIG11_M = 2
FIG11_REPS = 1000
FIG11_SIGMA = (4, 20, 26)
FIG11_DOMINANT = 0.7                # biased alphabet: (0.7, 0.3/(sigma-1), ...)

# Simulation is skipped (analytic curve only) when the expected number of
# dots per replicate exceeds this cap.
MAX_EXPECTED_DOTS = 1.5e8
CHUNK_DOTS = 2.0e7                  # target dots held in memory per chunk


# --------------------------------------------------------------------------
# Core: exact K_max for one replicate
# --------------------------------------------------------------------------
def _longest_streak(codes: np.ndarray) -> int:
    """Longest run of consecutive integers in an (unsorted) int64 array."""
    if codes.size == 0:
        return 0
    codes.sort()
    breaks = np.flatnonzero(np.diff(codes) != 1)
    bounds = np.concatenate(([-1], breaks, [codes.size - 1]))
    return int(np.diff(bounds).max())


def kmax_one(strings: np.ndarray, sigma: int) -> tuple[int, int]:
    """Exact longest hyperdiagonal run and dot count for an (M, l) int array."""
    M, l = strings.shape
    B = 2 * l - 1                                   # radix of one offset digit
    if (B ** (M - 1)) * (l + 1) >= 2 ** 63:
        raise OverflowError("code space exceeds int64; reduce l or M")

    pos = [[np.flatnonzero(strings[j] == c) for j in range(M)] for c in range(sigma)]
    # expected/actual dots per symbol, used to choose the chunking of o2 = i2 - i1
    n_dots = int(sum(np.prod([len(p) for p in pos[c]], dtype=np.float64) for c in range(sigma)))
    if n_dots == 0:
        return 0, 0
    n_chunks = max(1, math.ceil(n_dots / CHUNK_DOTS))
    edges = np.linspace(-(l - 1), l, n_chunks + 1).round().astype(np.int64)

    # precompute (i1, i2) pairs per symbol
    pairs = []
    for c in range(sigma):
        P1, P2 = pos[c][0], pos[c][1]
        if len(P1) == 0 or len(P2) == 0 or any(len(p) == 0 for p in pos[c][2:]):
            pairs.append(None)
            continue
        a1 = np.repeat(P1, len(P2))
        a2 = np.tile(P2, len(P1))
        pairs.append((a1, a2 - a1))

    best = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        parts = []
        for c in range(sigma):
            if pairs[c] is None:
                continue
            a1, o2 = pairs[c]
            m = (o2 >= lo) & (o2 < hi)
            if not m.any():
                continue
            i1 = a1[m].astype(np.int64)
            key = (o2[m] + (l - 1)).astype(np.int64)
            for j in range(2, M):
                Pj = pos[c][j].astype(np.int64)
                key = (key[:, None] * B + (Pj[None, :] - i1[:, None] + (l - 1))).ravel()
                i1 = np.repeat(i1, len(Pj))
            parts.append(key * (l + 1) + i1)
        if parts:
            best = max(best, _longest_streak(np.concatenate(parts)))
    return best, n_dots


def _replicate_batch(args):
    M, l, probs, seeds = args
    probs = np.asarray(probs, dtype=float)
    sigma = len(probs)
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        strings = rng.choice(sigma, size=(M, l), p=probs)
        out.append(kmax_one(strings, sigma))
    return out


# --------------------------------------------------------------------------
# Analytic approximations
# --------------------------------------------------------------------------
def p_dot(probs, M):
    probs = np.asarray(probs, dtype=float)
    return float(np.sum(probs ** M))


def eq12_printed(l, M, p):
    return math.log(l ** M * l) / -math.log(p)


def eq12_corrected(l, M, p):
    return math.log(l ** M) / -math.log(p)


def poisson_tail(l, M, p, kmax=400):
    """P(K_max >= k) for k = 1..kmax under the declumped Poisson approximation."""
    k = np.arange(1, kmax + 1, dtype=float)
    lf = float(l)
    inner = np.clip(lf - k, 0, None)
    lam = p ** k * (inner ** M * (1 - p) + (lf - k + 1).clip(0) ** M - inner ** M)
    return k, 1.0 - np.exp(-lam)


def poisson_mean(l, M, p):
    _, tail = poisson_tail(l, M, p, kmax=min(int(l), 2000))
    return float(tail.sum())


# --------------------------------------------------------------------------
# Experiment runner with caching
# --------------------------------------------------------------------------
@dataclass
class Result:
    M: int
    l: int
    probs: tuple
    kmax: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    dots: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    @property
    def sigma(self):
        return len(self.probs)

    @property
    def p(self):
        return p_dot(self.probs, self.M)


class Runner:
    def __init__(self, outdir, workers, seed, reps_scale):
        self.outdir = outdir
        self.workers = workers
        self.ss = np.random.SeedSequence(seed)
        self.reps_scale = reps_scale
        self.cache: dict = {}

    def expected_dots(self, M, l, probs):
        return (float(l) ** M) * p_dot(probs, M)

    def feasible(self, M, l, probs):
        return self.expected_dots(M, l, probs) <= MAX_EXPECTED_DOTS

    def run(self, M, l, probs, reps):
        probs = tuple(float(x) for x in probs)
        reps = max(2, int(round(reps * self.reps_scale)))
        key = (M, l, probs)
        if key in self.cache and len(self.cache[key].kmax) >= reps:
            return self.cache[key]
        cached = self._load_raw(M, l, probs, reps)
        if cached is not None:
            self.cache[key] = cached
            print(f"  M={M} l={l} sigma={len(probs)}: loaded {len(cached.kmax)} cached replicates")
            return cached
        # deterministic seeds per configuration
        cfg_seed = np.random.SeedSequence(
            [self.ss.entropy % (2 ** 32), M, l, int(1e6 * probs[0]), len(probs)])
        seeds = [int(s.generate_state(1)[0]) for s in cfg_seed.spawn(reps)]
        nb = max(1, min(len(seeds), self.workers * 4))
        batches = [(M, l, probs, seeds[i::nb]) for i in range(nb)]
        t0 = time.time()
        if self.workers > 1:
            with ProcessPoolExecutor(self.workers) as ex:
                res = [r for batch in ex.map(_replicate_batch, batches) for r in batch]
        else:
            res = [r for b in batches for r in _replicate_batch(b)]
        r = Result(M, l, probs, np.array([x[0] for x in res]), np.array([x[1] for x in res]))
        self.cache[key] = r
        print(f"  M={M} l={l} sigma={len(probs)} reps={reps}: "
              f"mean K_max={r.kmax.mean():.3f}  ({time.time() - t0:.1f}s)", flush=True)
        self._save_raw(r)
        return r

    def _raw_name(self, M, l, probs):
        tag = ("uniform" if len(set(probs)) == 1
               else "biased_p1-" + f"{max(probs):.3f}".replace(".", "p"))
        return os.path.join(self.outdir, f"raw_M{M}_l{l}_s{len(probs)}_{tag}.csv")

    def _load_raw(self, M, l, probs, reps):
        fn = self._raw_name(M, l, probs)
        if not os.path.exists(fn):
            return None
        with open(fn) as f:
            rows = list(csv.reader(f))
        stored = [float(x) for x in rows[0][0].split("=", 1)[1].split(",")]
        if len(stored) != len(probs) or not np.allclose(stored, probs, rtol=1e-4):
            return None
        data = np.array([[int(r[1]), int(r[2])] for r in rows[2:]])
        if len(data) < reps:
            return None
        return Result(M, l, probs, data[:, 0], data[:, 1])

    def _save_raw(self, r: Result):
        fn = self._raw_name(r.M, r.l, r.probs)
        if os.path.exists(fn):              # never replace a larger run with a smaller one
            with open(fn) as f:
                if sum(1 for _ in f) - 2 > len(r.kmax):
                    return
        with open(fn, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["# probs=" + ",".join(f"{x:.6g}" for x in r.probs)])
            w.writerow(["replicate", "K_max", "n_dots"])
            for i, (k, d) in enumerate(zip(r.kmax, r.dots)):
                w.writerow([i, int(k), int(d)])


def uniform(sigma):
    return [1.0 / sigma] * sigma


# --------------------------------------------------------------------------
# Table 1
# --------------------------------------------------------------------------
def make_table1(runner: Runner, l: int):
    print("Table 1")
    rows = []
    for sigma in TABLE1_SIGMA:
        for M in TABLE1_M:
            probs = uniform(sigma)
            p = p_dot(probs, M)
            row = dict(M=M, sigma=sigma, l=l, p_dot=p,
                       E_dots=float(l) ** M * p,
                       poisson=poisson_mean(l, M, p),
                       eq12_corrected=eq12_corrected(l, M, p),
                       eq12_printed=eq12_printed(l, M, p))
            if runner.feasible(M, l, probs):
                r = runner.run(M, l, probs, TABLE1_REPS[M])
                k = r.kmax
                row.update(R=len(k), mean=k.mean(), sd=k.std(ddof=1),
                           sem=k.std(ddof=1) / math.sqrt(len(k)),
                           median=float(np.median(k)),
                           p95=int(np.ceil(np.quantile(k, 0.95))),
                           p99=int(np.ceil(np.quantile(k, 0.99))),
                           max=int(k.max()), mean_dots=r.dots.mean())
            else:
                print(f"  M={M} sigma={sigma}: skipped simulation (E[dots] too large)")
            rows.append(row)

    cols = ["M", "sigma", "l", "R", "mean", "sd", "sem", "median", "p95", "p99", "max",
            "mean_dots", "E_dots", "poisson", "eq12_corrected", "eq12_printed"]
    with open(os.path.join(runner.outdir, "table1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

    def f(x, d=2):
        return "–" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))

    md = ["| M | σ | R | Mean ± s.d. | Median | 95th pct | 99th pct | Max | Poisson approx. | Eq. (12) corrected | E[#dots] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{rrrcrrrrrrr}", r"\hline",
           r"$M$ & $\sigma$ & $R$ & Mean $\pm$ s.d. & Median & $q_{0.95}$ & $q_{0.99}$ & Max & Poisson & Eq.~(12) & $\mathbb{E}[\#\text{dots}]$ \\",
           r"\hline"]
    for r in rows:
        ms = f"{r['mean']:.2f} ± {r['sd']:.2f}" if "mean" in r else "–"
        mt = f"${r['mean']:.2f} \\pm {r['sd']:.2f}$" if "mean" in r else "--"
        cells = [r["M"], r["sigma"], r.get("R", "–"), ms, f(r.get("median"), 1),
                 r.get("p95", "–"), r.get("p99", "–"), r.get("max", "–"),
                 f"{r['poisson']:.2f}", f"{r['eq12_corrected']:.2f}", f"{r['E_dots']:.3g}"]
        md.append("| " + " | ".join(str(c) for c in cells) + " |")
        cells[3] = mt
        tex.append(" & ".join(str(c).replace("–", "--") for c in cells) + r" \\")
    tex += [r"\hline", r"\end{tabular}"]
    with open(os.path.join(runner.outdir, "table1.md"), "w") as fh:
        fh.write(f"Table 1 (l = {l}, uniform alphabet). K_max = longest run of consecutive "
                 "dots along any hyperdiagonal of the full l^M orthotope.\n\n")
        fh.write("\n".join(md) + "\n")
    with open(os.path.join(runner.outdir, "table1.tex"), "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print("\n".join(md))
    return rows


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                         "savefig.bbox": "tight", "savefig.dpi": 300})
    return plt


COLORS = {4: "#1f77b4", 20: "#ff7f0e", 26: "#2ca02c"}


def _save(fig, outdir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"))
    print(f"  wrote {name}.pdf/.png")


def _sim_point(ax, runner, M, l, probs, reps, x, color, label=None):
    if not runner.feasible(M, l, probs):
        return False
    r = runner.run(M, l, probs, reps)
    ax.errorbar([x], [r.kmax.mean()], yerr=[r.kmax.std(ddof=1)], fmt="o", color=color,
                ms=5, capsize=3, label=label, zorder=3)
    return True


def fig5(runner, l):
    print("Fig. 5")
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    s_line = np.unique(np.round(np.logspace(np.log10(2), np.log10(max(FIG5_SIGMA)), 60)))
    ax.plot(s_line, [poisson_mean(l, 2, 1 / s) for s in s_line], "-", color="0.4",
            label="Poisson approximation")
    ax.plot(s_line, [eq12_corrected(l, 2, 1 / s) for s in s_line], "--", color="0.6",
            label="Eq. (12), corrected")
    first = True
    for s in FIG5_SIGMA:
        _sim_point(ax, runner, 2, l, uniform(s), FIG5_REPS, s, "C0",
                   "Simulation (mean ± s.d.)" if first else None)
        first = False
    ax.set_xscale("log", base=2)
    ax.set_xticks(FIG5_SIGMA, [str(s) for s in FIG5_SIGMA])
    ax.set_xlabel("Alphabet size σ")
    ax.set_ylabel(r"Mean longest random diagonal, $E[K_{\max}]$")
    ax.set_title(f"M = 2, ℓ = {l}, uniform alphabet")
    ax.legend()
    _save(fig, runner.outdir, "fig5")


def fig6(runner, l):
    print("Fig. 6")
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    Ms = list(TABLE1_M)
    for ax, s in zip(axes, TABLE1_SIGMA):
        Mx = np.array(Ms)
        ax.plot(Mx, [poisson_mean(l, M, s ** (1 - M)) for M in Ms], "-", color="0.4",
                label="Poisson approximation")
        ax.plot(Mx, [eq12_corrected(l, M, s ** (1 - M)) for M in Ms], "--", color="0.6",
                label="Eq. (12), corrected")
        first = True
        for M in Ms:
            _sim_point(ax, runner, M, l, uniform(s), TABLE1_REPS[M], M, COLORS[s],
                       "Simulation (mean ± s.d.)" if first else None)
            first = False
        ax.set_xticks(Ms)
        ax.set_xlabel("Number of sequences M")
        ax.set_title(f"σ = {s}")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(r"$E[K_{\max}]$")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Longest random hyperdiagonal vs number of sequences (ℓ = {l})", y=1.02)
    _save(fig, runner.outdir, "fig6")


def fig7(runner):
    print("Fig. 7")
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ranges = [np.arange(10, 101), np.unique(np.logspace(2, 6, 80).astype(int))]
    for ax, Ls in zip(axes, ranges):
        for s in TABLE1_SIGMA:
            ax.plot(Ls, [poisson_mean(int(L), 2, 1 / s) for L in Ls], "-", color=COLORS[s],
                    label=f"σ = {s}")
            for L in FIG7_SIM_L:
                if Ls.min() <= L <= Ls.max():
                    _sim_point(ax, runner, 2, L, uniform(s), FIG7_SIM_REPS, L, COLORS[s])
        ax.set_xlabel("Sequence length ℓ")
        ax.set_ylabel(r"$E[K_{\max}]$")
    axes[1].set_xscale("log")
    axes[0].set_title("Short sequences (ℓ = 10–100), M = 2")
    axes[1].set_title("Logarithmic scaling, M = 2")
    axes[0].legend(title="lines: Poisson approx.\nmarkers: simulation", fontsize=8,
                   title_fontsize=8)
    _save(fig, runner.outdir, "fig7")


def fig8(runner, l):
    print("Fig. 8")
    plt = _plt()
    M = FIG8_M
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (s, dists) in zip(axes, FIG8_DISTS.items()):
        for ci, (name, probs) in enumerate(dists.items()):
            probs = np.asarray(probs) / np.sum(probs)
            p = p_dot(probs, M)
            k, tail = poisson_tail(l, M, p, kmax=40)
            col = f"C{ci}"
            ax.semilogy(k, tail, "-", color=col, label=f"{name}  ($p_M$={p:.3g})")
            if runner.feasible(M, l, probs):
                r = runner.run(M, l, probs, FIG8_REPS)
                ks = np.arange(1, r.kmax.max() + 1)
                emp = np.array([(r.kmax >= kk).mean() for kk in ks])
                ax.semilogy(ks, emp, "o", color=col, ms=4)
        ax.set_ylim(1e-6, 1.5)
        ax.set_xlim(0.5, 30)
        ax.set_xlabel("Diagonal length L")
        ax.set_ylabel(r"$P(K_{\max} \geq L)$")
        ax.set_title(f"σ = {s}, M = {M}, ℓ = {l}")
        ax.legend(fontsize=7, title="lines: Poisson approx. (independence; overestimates under bias)\nmarkers: simulation",
                  title_fontsize=7)
    fig.suptitle("Effect of symbol-frequency bias on the longest random hyperdiagonal", y=1.02)
    _save(fig, runner.outdir, "fig8")


def fig9(runner):
    print("Fig. 9")
    plt = _plt()
    fig, axes = plt.subplots(1, len(FIG9_L), figsize=(4.2 * len(FIG9_L), 3.8))
    for ax, L in zip(axes, FIG9_L):
        for s in TABLE1_SIGMA:
            Ms = list(FIG9_M)
            ax.plot(Ms, [poisson_mean(L, M, s ** (1 - M)) for M in Ms], "-", color=COLORS[s],
                    label=f"σ = {s}")
            for M in Ms:
                _sim_point(ax, runner, M, L, uniform(s), FIG9_REPS, M, COLORS[s])
        ax.set_xticks(FIG9_M)
        ax.set_xlabel("Number of sequences M")
        ax.set_title(f"ℓ = {L}")
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(r"$E[K_{\max}]$")
    axes[0].legend(title="lines: Poisson approx.\nmarkers: simulation", fontsize=8,
                   title_fontsize=8)
    _save(fig, runner.outdir, "fig9")


def eq11_expected_runs(l, M, p, k):
    """Eq. (11), corrected: expected number of random runs of length >= k."""
    return (float(l) ** M) * p ** np.asarray(k, dtype=float)


def fig10(runner, l):
    print("Fig. 10")
    plt = _plt()
    fig, axes = plt.subplots(1, len(TABLE1_SIGMA), figsize=(4.3 * len(TABLE1_SIGMA), 4.0),
                             sharey=True)
    k = np.arange(1, 21)
    for ax, s in zip(axes, TABLE1_SIGMA):
        for ci, M in enumerate(FIG10_M):
            p = s ** (1 - M)
            col = f"C{ci}"
            ax.semilogy(k, eq11_expected_runs(l, M, p, k), "-", color=col, label=f"M = {M}")
            km = eq12_corrected(l, M, p)
            ax.plot([km], [1.0], "v", color=col, ms=7, mec="k", mew=0.5, zorder=4)
            if runner.feasible(M, l, uniform(s)):
                r = runner.run(M, l, uniform(s), TABLE1_REPS[M])
                ks = np.arange(1, r.kmax.max() + 1)
                emp = np.array([(r.kmax >= kk).mean() for kk in ks])
                ax.semilogy(ks, emp, "o", color=col, mfc="white", ms=5, zorder=3)
        ax.axhline(1.0, color="k", lw=0.8)
        ax.axhline(FIG10_ALPHA, color="k", lw=0.8, ls=":")
        ax.text(20, 1.3, r"$E_k = 1$", ha="right", va="bottom", fontsize=8)
        ax.text(20, FIG10_ALPHA * 1.3, rf"$\alpha = {FIG10_ALPHA}$", ha="right", va="bottom",
                fontsize=8)
        ax.set_ylim(1e-4, 1e9)
        ax.set_xlim(0.5, 20.5)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlabel("Hyperdiagonal length k")
        ax.set_title(f"σ = {s}, ℓ = {l}")
    axes[0].set_ylabel(r"$E_k$ (lines);  $P(K_{\max} \geq k)$ (markers)")
    axes[0].legend(title="lines: Eq. (11)\nmarkers: simulation\n▼: Eq. (12)",
                   fontsize=8, title_fontsize=8, loc="upper right")
    fig.suptitle("Expected number of random hyperdiagonals of length ≥ k", y=1.02)
    _save(fig, runner.outdir, "fig10")


def fig11(runner, l):
    print("Fig. 11")
    plt = _plt()
    M = FIG11_M
    fig, axes = plt.subplots(1, len(FIG11_SIGMA), figsize=(4.3 * len(FIG11_SIGMA), 3.8))
    for ax, s in zip(axes, FIG11_SIGMA):
        dists = {"Uniform": uniform(s),
                 f"Biased ({FIG11_DOMINANT:.1f}, {1 - FIG11_DOMINANT:.1f}/{s - 1}, …)":
                     [FIG11_DOMINANT] + [(1 - FIG11_DOMINANT) / (s - 1)] * (s - 1)}
        top = 0
        for ci, (name, probs) in enumerate(dists.items()):
            r = runner.run(M, l, probs, FIG11_REPS)
            p = p_dot(probs, M)
            vals, counts = np.unique(r.kmax, return_counts=True)
            col = ["C0", "C1"][ci]
            ax.bar(vals, counts, width=0.9, color=col, alpha=0.6,
                   label=f"{name}: mean {r.kmax.mean():.2f}")
            ax.axvline(eq12_corrected(l, M, p), color=col, ls="--", lw=1.5)
            top = max(top, int(r.kmax.max()))
        ax.set_xticks(range(0, top + 2, 2 if top > 12 else 1))
        ax.set_xlim(0.3, top + 0.8)
        ax.set_xlabel(r"Longest random diagonal $K_{\max}$")
        ax.set_title(f"σ = {s}, M = {M}, ℓ = {l}")
        ax.legend(fontsize=7, title="dashed: Eq. (12)", title_fontsize=7)
    axes[0].set_ylabel(f"Frequency (of {int(round(FIG11_REPS * runner.reps_scale))} replicates)")
    _save(fig, runner.outdir, "fig11")


# --------------------------------------------------------------------------
def self_test():
    """Brute-force check of kmax_one on small random instances."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        M = int(rng.integers(2, 5)); l = int(rng.integers(2, 12)); s = int(rng.integers(1, 4))
        S = rng.integers(0, s, (M, l))
        A = np.ones((l,) * M, bool)
        for j in range(1, M):
            sh0 = [1] * M; sh0[0] = l; shj = [1] * M; shj[j] = l
            A &= S[0].reshape(sh0) == S[j].reshape(shj)
        best, Bm, k = (1 if A.any() else 0), A, 1
        while Bm.any() and k < l:
            Bm = Bm[(slice(0, -1),) * M] & A[(slice(k, None),) * M]
            if Bm.any():
                best = k + 1
            k += 1
        got, nd = kmax_one(S, s)
        assert got == best and nd == int(A.sum()), (M, l, s, got, best)
    print("self-test passed (300 random brute-force comparisons)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", default=["table1", "fig5", "fig6", "fig7", "fig8", "fig9", "fig10", "fig11"])
    ap.add_argument("--l", type=int, default=DEFAULT_L)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--reps-scale", type=float, default=1.0,
                    help="multiply every replicate count (e.g. 0.05 for a quick look)")
    ap.add_argument("--quick", action="store_true", help="same as --reps-scale 0.05")
    ap.add_argument("--out", default="out")
    ap.add_argument("--skip-self-test", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.reps_scale = 0.05
    os.makedirs(a.out, exist_ok=True)
    if not a.skip_self_test:
        self_test()
    runner = Runner(a.out, a.workers, a.seed, a.reps_scale)
    t0 = time.time()
    if "table1" in a.only:
        make_table1(runner, a.l)
    if "fig5" in a.only:
        fig5(runner, a.l)
    if "fig6" in a.only:
        fig6(runner, a.l)
    if "fig7" in a.only:
        fig7(runner)
    if "fig8" in a.only:
        fig8(runner, a.l)
    if "fig9" in a.only:
        fig9(runner)
    if "fig10" in a.only:
        fig10(runner, a.l)
    if "fig11" in a.only:
        fig11(runner, a.l)
    print(f"done in {time.time() - t0:.0f}s; outputs in {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
