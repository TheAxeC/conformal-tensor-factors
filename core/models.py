"""The two block-term families of the paper, behind one interface.

"ll1" is the rank-(L,L,1) model of core/btd.py, with a scalar loading per block; "core" is the per-record-core model
of core/coreblocks.py, with an L x L core per block, whose loading is the vector of its L * L entries.
"""

import numpy as np

from core.btd import BlockTermLL1
from core.coreblocks import CoreBlocks

MODEL = {"ll1": BlockTermLL1, "core": CoreBlocks}


def fit(family, X, K, L, rng):
    """A model of the family with K blocks of rank L fitted on the beats X (N, 12, T), its start drawn from rng."""
    return MODEL[family](K, L, seed=int(rng.integers(2**31))).fit(X)


def block_scores(family, m, X):
    """(n, K, d) block scores: the scalar score (d = 1) or the flattened core (d = L * L)."""
    if family == "ll1":
        return m.scores(X)[:, :, None]
    G = m.cores(X)
    return G.reshape(G.shape[0], G.shape[1], -1)


def heldout_error(family, m, X):
    """Relative reconstruction error of the beats X under model m (scores by the ridge projection on its blocks)."""
    Xc = (X - m.x_mean).reshape(X.shape[0], -1)
    if family == "ll1":
        recon = m.scores(X) @ m.W.reshape(m.n_blocks, -1)
    else:
        recon = np.einsum("nrab,ira,jrb->nij", m.cores(X), np.stack(m.A, axis=1), np.stack(m.B, axis=1)).reshape(X.shape[0], -1)
    return float(np.linalg.norm(Xc - recon) / np.linalg.norm(Xc))
