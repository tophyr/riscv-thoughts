#!/usr/bin/env python3
"""How large an exact linear lift of the ALU must be. For every instruction f
to act on a value embedding ψ as a matrix, K ψ(x) = ψ(f(x)), the span of ψ's
coordinates must be a space of functions on the values closed under
composition with every f, and ψ must tell every value apart for a decoder
(of any form) to read it. This finds the smallest such space on n-bit
values for an operation set that generates a group.

The space decomposes into the invariant pieces of the group's permutation
action, read off as the eigenspaces of a random element of its commutant
(spanned by the group's orbits on pairs of values). The answer is the
smallest union of pieces whose functions separate the values. Reads no model.

Each operation family alone is compact: x+c for every c acts on the 2
dimensions of e^{2πix/N}, which separate every value, and x^c for every c on
the n bits. Together, the invariant pieces have dimensions 1, 1, 2, 4, ...,
2^(n-1), and only the largest separates the values, so an exact lift needs
2^(n-1) dimensions — 2^31 at 32 bits. This computes that for ADDI and XORI
together.

Usage: linear_lift.py [max_bits]   (default 7; the cost grows as 4^n)
"""
import itertools
import sys

import numpy as np


def orbitals(N, gens):
    """The group's orbits on ordered pairs of values, as N×N masks."""
    parent = np.arange(N * N)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for g in gens:
        for x in range(N):
            for y in range(N):
                a, b = find(x * N + y), find(g[x] * N + g[y])
                if a != b:
                    parent[a] = b
    lab = np.array([find(i) for i in range(N * N)]).reshape(N, N)
    return [lab == u for u in np.unique(lab)]


def smallest_separating(N, gens):
    """(dimensions of the invariant pieces, the smallest dimension of a union
    of pieces that separates every value)."""
    rng = np.random.default_rng(0)
    C = sum(rng.normal() * o for o in orbitals(N, gens))
    w, V = np.linalg.eigh(C + C.T)
    blocks, cur = [], [0]
    for i in range(1, N):
        if abs(w[i] - w[cur[-1]]) < 1e-8:
            cur.append(i)
        else:
            blocks.append(cur)
            cur = [i]
    blocks.append(cur)
    best = None
    for r in range(1, len(blocks) + 1):
        for combo in itertools.combinations(range(len(blocks)), r):
            cols = np.concatenate([V[:, blocks[b]] for b in combo], 1)
            if best is not None and cols.shape[1] >= best:
                continue
            if len({tuple(row) for row in np.round(cols, 9)}) == N:
                best = cols.shape[1]
    return sorted(len(b) for b in blocks), best


def main():
    max_bits = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    print('smallest exact linear lift that separates every value')
    for n in range(2, max_bits + 1):
        N = 1 << n
        x = np.arange(N)
        addi = [(x + 1) % N]
        xori = [x ^ (1 << j) for j in range(n)]
        pieces, best = smallest_separating(N, addi + xori)
        print(f'  n={n} N={N:4d}: ADDI, XORI {best}   (invariant pieces {pieces})', flush=True)


if __name__ == '__main__':
    main()
