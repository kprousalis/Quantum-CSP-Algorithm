"""
Classical emulation of Alg. 2.1 (shift d = 0) and Alg. 2.2 (shift d >= 1) for five fixed protein
strings of length 32 (M = 5, l = 32, N = 32^5 = 33.5 million cells).

For each shift it reports, as in alg21_demo.py:
  - the number of dots of the original, shifted and ANDed (filtered) orthotope,
  - the distribution of maximal hyperdiagonal run lengths in each of the three,
  - the probability that one ideal measurement after amplitude amplification lands on a run of at
    least L_TARGET cells (ideal amplification samples uniformly over the marked cells),
  - the predictions of Section 4.1 / 8.2 (E_1 and E_noise) for comparison.

The orthotope is built with NumPy broadcasting (no Python loop over the 33.5 million cells).
"""
import math
from collections import Counter

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

STRINGS = [
    "CGAACGGCGCGGGGCACACACGGGGTTGCCTG",
    "ATGTAAGCTTCGGTAGTGGTGACAGGTTGCGG",
    "TGCCTAAACAGGAGCCTCTGTTTGTGCTCGCC",
    "CGCGCCCGATGGGCAAATAGTCTGTTGAGTCC",

#    "GTTGCTACCCTCGTAATAGAGTTTACCTTGTT",
#    "GCCGCACTCGCGATTAACTACGCTTAGCCTCC",
#    "TGTAGTAGCTTCGACTTTGGAACTCCTTGCAA",
#    "CCATCGTTCCTCGTTCGATGGCACCCGGGGGT",

#    "IHQMCDWPEGFEGADWVCHRSETSGHVEDGML",
#    "ITHTSMVYLMHQDPFLTLKVADTTTCGQDVLQ",
#    "THKTTCVNYWGGMDWPCHHEYFEFELGCYMVD",
#    "AFSRERCPMYLKSVSTARCYEVYPKWSYMFGG",
#    "SRIQKMLMLEVDCWRSETWKNWLPQFHKKTTS",
]
SHIFTS = [0, 2]          # d = 0: Alg. 2.1;  d = 1: one round of Alg. 2.2
L_TARGET = 3             # a measured cell is accepted if it lies on a run of >= L_TARGET dots
EPS = 0.05               # noise tolerance of the protocol (Section 8.2)

M = len(STRINGS)
ELL = len(STRINGS[0])
assert all(len(s) == ELL for s in STRINGS)
ALPHABET = sorted(set("".join(STRINGS)))
CODE = {s: i for i, s in enumerate(ALPHABET)}


# ------------------------------
# M-dimensional dot matrix (orthotope) by broadcasting
# ------------------------------
def build_dot_matrix(strings):
    codes = [np.array([CODE[c] for c in s], dtype=np.int16) for s in strings]
    m = len(codes)

    def axis_view(arr, ax):
        shape = [1] * m
        shape[ax] = len(arr)
        return arr.reshape(shape)

    first = axis_view(codes[0], 0)
    dot = np.ones([len(c) for c in codes], dtype=bool)
    for ax in range(1, m):
        dot &= (first == axis_view(codes[ax], ax))
    return dot


# ------------------------------
# Non-cyclic diagonal shift: shifted[x] = dot[x + d*v]  (cells that leave the orthotope -> 0)
# so that  dot & shifted  is the filtered predicate O_1(x) = O_0(x) and O_0(x + d v) and V_d(x)
# ------------------------------
def diagonal_shift(matrix, d):
    if d == 0:
        return matrix.copy()
    shifted = np.zeros_like(matrix)
    dst = tuple(slice(0, n - d) for n in matrix.shape)
    src = tuple(slice(d, n) for n in matrix.shape)
    shifted[dst] = matrix[src]
    return shifted


# ------------------------------
# Maximal hyperdiagonal runs (sparse: walks only from run starts)
# ------------------------------
def diagonal_runs(matrix):
    pts = np.argwhere(matrix)
    dots = set(map(tuple, pts.tolist()))
    runs = []
    for x in dots:
        prev = tuple(i - 1 for i in x)
        if prev in dots:
            continue                      # not the start of a maximal run
        length, cur = 0, x
        while cur in dots:
            length += 1
            cur = tuple(i + 1 for i in cur)
        runs.append((length, x))
    return runs


def longest_common_substring(strings):
    best = []
    for L in range(1, len(strings[0]) + 1):
        found = [strings[0][i:i + L] for i in range(len(strings[0]) - L + 1)
                 if all(strings[0][i:i + L] in s for s in strings[1:])]
        if not found:
            break
        best = sorted(set(found))
    return best


# ------------------------------
# Predictions (Section 4.1, Eqs. (11) and (24))
# ------------------------------
def p_dot(strings):
    """Dot probability p_M = sum_c prod_m f_m(c), with f_m the symbol frequencies of string m
    (equals sum_i p_i^M when all strings share the same frequencies p_i)."""
    freqs = [Counter(s) for s in strings]
    return sum(np.prod([f[c] / len(s) for f, s in zip(freqs, strings)]) for c in ALPHABET)


def exact_dot_count(strings):
    freqs = [Counter(s) for s in strings]
    return sum(int(np.prod([f[c] for f in freqs])) for c in ALPHABET)


def e_noise(r, d, p):
    return (ELL - r * d) ** M * p ** (r + 1)


# ------------------------------
# Plot (same layout as alg21_demo.py)
# ------------------------------
def plot_distributions(dists, d, summary, fname):
    all_x = set().union(*[k.keys() for k in dists])
    x_max = max(all_x) if all_x else 1
    x_vals = list(range(1, x_max + 1))
    ys = [[k.get(x, 0) for x in x_vals] for k in dists]
    y_max = max([max(y) for y in ys if y] + [1])

    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2))
    titles = ["Distribution of Unshifted QDP",
              f"Distribution of Shifted QDP (d = {d})",
              "Distribution of ANDed QDP"]
    for ax, y, title in zip(axes, ys, titles):
        bars = ax.bar(x_vals, y, width=0.6)
        ax.bar_label(bars, labels=[str(v) if v else "" for v in y], fontsize=9)
        ax.set_title(title)
        ax.set_xlabel("Hyperdiagonal length")
        ax.set_ylabel("Count")
        ax.set_xlim(0.3, max(x_max, 3) + 0.7)
        ax.set_ylim(0, y_max * 1.12 + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout(rect=(0, 0, 1, 0.77))
    fig.text(0.5, 0.995, f"σ = {len(ALPHABET)}, ℓ = {ELL}, M = {M}, shift d = {d}   |   {summary}",
             ha="center", va="top", fontsize=11)
    seq_text = "\n".join(f"S{i + 1}: {s}" for i, s in enumerate(STRINGS))
    fig.text(0.5, 0.94, seq_text, ha="center", va="top", fontsize=10.5,
             family="monospace", multialignment="left", linespacing=1.3)
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


# ------------------------------
# Main program
# ------------------------------
def main():
    print("Sequences:")
    for i, s in enumerate(STRINGS):
        print(f"  S{i + 1}: {s}")
    lcs = longest_common_substring(STRINGS)
    print(f"Longest common substring(s) of all {M} strings: {lcs} (length {len(lcs[0]) if lcs else 0})")

    p = p_dot(STRINGS)
    N = ELL ** M
    print(f"\nOrthotope: N = {ELL}^{M} = {N:,} cells; dot probability p_M = {p:.3e} "
          f"(uniform alphabet: {len(ALPHABET) ** (1 - M):.3e})")

    dot = build_dot_matrix(STRINGS)
    n_dots = int(dot.sum())
    print(f"Dots: {n_dots}  (exact count from symbol frequencies: {exact_dot_count(STRINGS)};  "
          f"E_1 = l^M p_M = {N * p:.0f};  uniform-alphabet estimate l^M sigma^(1-M) = "
          f"{N * len(ALPHABET) ** (1 - M):.0f})")

    for d in SHIFTS:
        shifted = diagonal_shift(dot, d)
        anded = dot & shifted
        runs = [diagonal_runs(mat) for mat in (dot, shifted, anded)]
        dists = [Counter(length for length, _ in r) for r in runs]
        omega = int(anded.sum())
        # cells of the filtered orthotope that lie on a run of >= L_TARGET original dots
        good = 0
        if omega:
            orig_runs = {}
            for length, start in runs[0]:
                for t in range(length):
                    orig_runs[tuple(i + t for i in start)] = length
            good = sum(1 for x in map(tuple, np.argwhere(anded).tolist())
                       if orig_runs.get(x, 0) >= L_TARGET)
        p_hit = good / omega if omega else 0.0
        alg = "Alg. 2.1 (no filtering)" if d == 0 else f"Alg. 2.2, one round, d = {d}"
        pred = N * p if d == 0 else e_noise(1, d, p)
        print(f"\n--- {alg} ---")
        print(f"  marked cells Omega = {omega}   (prediction: {pred:.1f})")
        for name, dist in zip(("original", "shifted ", "ANDed   "), dists):
            print(f"  runs in {name}: " + (", ".join(f"length {k}: {v}" for k, v in sorted(dist.items()))
                                          or "none"))
        if omega:
            print(f"  one measurement lands on a run of >= {L_TARGET} dots with probability "
                  f"{good}/{omega} = {p_hit:.3f}; otherwise verification rejects it")
        else:
            print("  Omega = 0: amplification leaves the uniform superposition unchanged, every measured "
                  "cell fails verification, and the algorithm reports no common substring")
        summary = f"marked cells Ω = {omega},  P(hit run ≥ {L_TARGET}) = {p_hit:.2f}"
        print("  figure:", plot_distributions(dists, d, summary, f"alg21_5strings_d{d}.png"))

    print(f"\nProtocol of Section 8.2 (p_M from the observed frequencies, eps = {EPS}):")
    print(f"  Step 1: E_1 = {N * p:.0f}  >  eps*L for any L <= {ELL}  ->  Alg. 2.1 is not applicable")
    for r in range(1, 5):
        print(f"  r = {r}, d = 1: E_noise = (l - r)^M p_M^(r+1) = {e_noise(r, 1, p):.2e}"
              + ("   <= eps" if e_noise(r, 1, p) <= EPS else ""))


if __name__ == "__main__":
    main()
