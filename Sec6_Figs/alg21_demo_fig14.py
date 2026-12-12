import random
from collections import Counter
from itertools import product

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")   # sigma = 20 (amino acids)
SEQ_LEN = 8                               # l
DIM = 5                                   # M
PLANT_LEN = 7                             # L, length of the planted common substring
DISTINCT_MOTIF = True                     # substring without repeated symbols
N_TRIALS = 2000                           # random instances for the success estimate
SEED = 1


# ------------------------------
# Random strings with a planted common substring
# ------------------------------
def generate_sequences(dim, rng):
    if DISTINCT_MOTIF:
        motif = "".join(rng.sample(ALPHABET, PLANT_LEN))
    else:
        motif = "".join(rng.choice(ALPHABET) for _ in range(PLANT_LEN))
    seqs, starts = [], []
    for _ in range(dim):
        s = [rng.choice(ALPHABET) for _ in range(SEQ_LEN)]
        j = rng.randrange(SEQ_LEN - PLANT_LEN + 1)   # random start in each string
        s[j:j + PLANT_LEN] = motif
        seqs.append("".join(s))
        starts.append(j)
    return seqs, motif, tuple(starts)


# ------------------------------
# Build N-dimensional dot matrix
# ------------------------------
def build_dot_matrix(seqs):
    dim = len(seqs)
    matrix = np.zeros([SEQ_LEN] * dim, dtype=np.uint8)
    for index in product(range(SEQ_LEN), repeat=dim):
        if len({seqs[i][index[i]] for i in range(dim)}) == 1:
            matrix[index] = 1
    return matrix


# ------------------------------
# Diagonal shift (shift = 0 returns the matrix unchanged)
# ------------------------------
def diagonal_shift(matrix, shift):
    if shift == 0:
        return matrix.copy()
    shifted = np.zeros_like(matrix)
    src = tuple(slice(0, n - shift) for n in matrix.shape)
    dst = tuple(slice(shift, n) for n in matrix.shape)
    shifted[dst] = matrix[src]
    return shifted


# ------------------------------
# Maximal diagonal run lengths
# ------------------------------
def diagonal_runs(matrix):
    N = matrix.shape[0]
    visited, runs = set(), []
    for index in product(range(N), repeat=matrix.ndim):
        if matrix[index] == 1 and index not in visited:
            length, current = 0, index
            while all(i < N for i in current) and matrix[current] == 1:
                visited.add(current)
                length += 1
                current = tuple(i + 1 for i in current)
            runs.append(length)
    return runs


# ------------------------------
# Probability that one Alg. 2.1 measurement returns a planted-substring dot.
# Ideal amplitude amplification gives a uniform distribution over all dots.
# ------------------------------
def success_probability(matrix, starts):
    n_dots = int(matrix.sum())
    planted = {tuple(j + t for j in starts) for t in range(PLANT_LEN)}
    return PLANT_LEN / n_dots, n_dots - len(planted)


# ------------------------------
# Plot distributions
# ------------------------------
def plot_distributions(dists, seqs, shift, motif, p_succ, n_noise):
    all_x = set().union(*[d.keys() for d in dists])
    x_max = max(all_x) if all_x else 1
    x_vals = list(range(1, max(x_max, 1) + 1))
    ys = [[d.get(x, 0) for x in x_vals] for d in dists]
    y_max = max([max(y) for y in ys if y] + [1])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    titles = ["Distribution of Unshifted QDP",
              f"Distribution of Shifted QDP (s = {shift})",
              "Distribution of ANDed QDP"]
    for ax, y, title in zip(axes, ys, titles):
        ax.bar(x_vals, y)
        ax.set_title(title)
        ax.set_xlabel("Hyperdiagonal length")
        ax.set_ylabel("Count")
        ax.set_xlim(0.3, SEQ_LEN + 0.7)
        ax.set_ylim(0, y_max + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    seq_text = "\n".join(f"S{i + 1}: {s}" for i, s in enumerate(seqs))
    fig.suptitle(
        f"\n"
        f"σ = {len(ALPHABET)}, ℓ = {SEQ_LEN}, M = {len(seqs)}, shift d = {shift}, "
        f"planted substring '{motif}' (L = {PLANT_LEN})\n"
        f"random dots: {n_noise},  P(measurement hits substring) = {p_succ:.2f}\n{seq_text}",
        fontsize=10, y=1.02)
    plt.tight_layout()
    fig.savefig("alg21_demo.png", dpi=200, bbox_inches="tight")
    plt.show()


# ------------------------------
# Main program
# ------------------------------
def main():
    rng = random.Random(SEED)
    shift = 0                                   # Alg. 2.1 is the shift = 0 case

    # one illustrative instance
    seqs, motif, starts = generate_sequences(DIM, rng)
    print("Sequences:")
    for i, s in enumerate(seqs):
        print(f"  S{i + 1}: {s}   (substring starts at {starts[i]})")

    dot = build_dot_matrix(seqs)
    shifted = diagonal_shift(dot, shift)
    anded = dot & shifted
    dists = [Counter(diagonal_runs(m)) for m in (dot, shifted, anded)]
    p_succ, n_noise = success_probability(anded, starts)
    print(f"dots: {int(anded.sum())} (random: {n_noise}),  success probability: {p_succ:.3f}")

    # many random instances: average random dots and success probability
    noise, succ = [], []
    for _ in range(N_TRIALS):
        s, _, st = generate_sequences(DIM, rng)
        p, n = success_probability(build_dot_matrix(s), st)
        noise.append(n)
        succ.append(p)
    sigma = len(ALPHABET)
    e0 = SEQ_LEN ** DIM / sigma ** (DIM - 1)
    induced = PLANT_LEN * ((1 + (SEQ_LEN - PLANT_LEN) / sigma) ** DIM - 1)
    print(f"\nOver {N_TRIALS} instances: mean extra dots = {np.mean(noise):.3f} "
          f"(prediction: random {e0:.3f} + substring-induced {induced:.3f} = {e0 + induced:.3f}), "
          f"no random dots in {np.mean(np.array(noise) == 0):.1%} of instances, "
          f"mean success probability = {np.mean(succ):.3f}")

    plot_distributions(dists, seqs, shift, motif, p_succ, n_noise)


if __name__ == "__main__":
    main()
