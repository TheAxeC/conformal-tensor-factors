"""Matching the blocks of one fitted block-term model to those of a reference model.

Every matcher returns, for each reference block l, the index of the matched block of the other model
and the sign that maps its score onto the reference block's orientation.

Route 1 (alignment) matches blocks by the absolute cosine between the block weight matrices. Route 2
(gauge-invariant) matches blocks by the principal angles between their column and row subspaces, which
is invariant to sign and to any rotation inside a block, and takes the sign from the weight cosine.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _assign(similarity):
    rows, cols = linear_sum_assignment(-similarity)
    match = np.empty(similarity.shape[1], dtype=int)
    match[cols] = rows
    return match


def _cosine(model, ref):
    Wm = model.W.reshape(model.n_blocks, -1)
    Wr = ref.W.reshape(ref.n_blocks, -1)
    return Wm @ Wr.T


def _signs(model, ref, match):
    cos = _cosine(model, ref)
    return np.sign(cos[match, np.arange(ref.n_blocks)])


def match_cosine(model, ref):
    match = _assign(np.abs(_cosine(model, ref)))
    return match, _signs(model, ref, match)


def subspace_similarity(model, ref):
    """Mean squared cosine of the principal angles, column and row spaces averaged."""
    S = np.empty((model.n_blocks, ref.n_blocks))
    for k in range(model.n_blocks):
        for l in range(ref.n_blocks):
            cu = np.linalg.norm(model.U[k].T @ ref.U[l]) ** 2
            cv = np.linalg.norm(model.V[k].T @ ref.V[l]) ** 2
            S[k, l] = (cu + cv) / (2 * model.rank)
    return S


def match_subspace(model, ref):
    match = _assign(subspace_similarity(model, ref))
    return match, _signs(model, ref, match)


def identity(model, ref):
    return np.arange(ref.n_blocks), np.ones(ref.n_blocks)
