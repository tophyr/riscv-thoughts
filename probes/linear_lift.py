#!/usr/bin/env python3
"""How large an exact linear lift of the ALU must be: the dimension of the
smallest space of observables on n-bit values that contains a starting set
and is closed under composition with every operation of a set — the space an
embedding ψ must span for each operation to act on it as a matrix K with
K ψ(x) = ψ(f(x)) exactly.

  chars   the dyadic Fourier phases e^{2πi x / 2^(j+1)} and 1, from which a
          nonlinear decoder reads every bit
  bits    the n bits and 1

A row's dimension at N = 2^n is the whole function space: no smaller lift
exists for that operation set. Reads no model.

Usage: linear_lift.py [max_bits]   (default 6; the cost grows as 4^n)
"""
import sys

import numpy as np


def closure_dim(n, ops, start):
    """Dimension of span{g ∘ f1 ∘ ... ∘ fk : g in start, fi in ops}."""
    N = 1 << n
    basis = np.zeros((0, N), complex)

    def add(v):
        nonlocal basis
        q = v - basis.T @ (basis.conj() @ v)
        if np.linalg.norm(q) > 1e-8:
            basis = np.vstack([basis, q / np.linalg.norm(q)])
            return True
        return False

    queue = [s for s in start if add(s)]
    while queue and basis.shape[0] < N:
        g = queue.pop()
        for f in ops:
            h = g[f]
            if add(h):
                queue.append(h)
    return basis.shape[0]


def main():
    max_bits = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    print('dimension of the smallest exact linear lift, by operation set and start')
    for n in range(2, max_bits + 1):
        N = 1 << n
        x = np.arange(N)
        one = np.ones(N, complex)
        chars = [np.exp(2j * np.pi * x / 2 ** (j + 1)) for j in range(n)] + [one]
        bits = [((x >> j) & 1).astype(complex) for j in range(n)] + [one]
        addi = [(x + c) % N for c in range(N)]
        xori = [x ^ c for c in range(N)]
        andi = [x & c for c in range(N)]
        slli = [(x << k) % N for k in range(n)]
        rows = [('ADDI, SLLI on chars', closure_dim(n, addi + slli, chars)),
                ('XORI, ANDI, SLLI on bits', closure_dim(n, xori + andi + slli, bits)),
                ('ADDI, XORI on chars', closure_dim(n, addi + xori, chars)),
                ('ADDI, XORI on bits', closure_dim(n, addi + xori, bits))]
        print(f'  n={n:2d} N={N:4d}: ' + '   '.join(f'{k} {v}' for k, v in rows), flush=True)


if __name__ == '__main__':
    main()
