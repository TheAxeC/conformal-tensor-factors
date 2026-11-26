"""Unsupervised rank-(L,L,1) block-term decomposition of a sample x rows x columns tensor.

The tensor of N matrix-valued samples X_n (I x J) is modelled as X_n = sum_r c_{n,r} A_r B_r^T, with
A_r (I x L) and B_r (J x L). It is fitted by alternating least squares from a random start. Its gauge
is the full block-term gauge: the block order depends on the start, each block's sign can move between
A_r B_r^T and c_r, and a rotation inside a block leaves A_r B_r^T unchanged.

After fitting, each block matrix S_r = A_r B_r^T is scaled to unit Frobenius norm (the scale moves
into c), and the score of a new sample is the ridge least-squares coefficient vector c on the S_r.
"""

import numpy as np


def ridge_coefficients(S, Xflat, ridge):
    """Coefficients c minimizing ||x - c S||^2 + lam ||c||^2 per row of Xflat, lam scaled to S S^T.

    The ridge term keeps two nearly collinear blocks from fitting large coefficients that cancel (the
    degenerate solutions of block-term ALS).
    """
    gram = S @ S.T
    lam = ridge * np.trace(gram) / gram.shape[0]
    return np.linalg.solve(gram + lam * np.eye(gram.shape[0]), S @ Xflat.T).T


class BlockTermLL1:
    def __init__(self, n_blocks, rank, n_iter=200, tol=1e-8, restarts=3, seed=0, ridge=1e-2):
        self.n_blocks = n_blocks
        self.rank = rank
        self.ridge = ridge
        self.n_iter = n_iter
        self.tol = tol
        self.restarts = restarts
        self.seed = seed

    def _als(self, X, rng):
        N, I, J = X.shape
        R, L = self.n_blocks, self.rank
        A = rng.standard_normal((I, R, L))
        B = rng.standard_normal((J, R, L))
        C = rng.standard_normal((N, R))
        norm_x = np.linalg.norm(X)
        prev = np.inf
        for _ in range(self.n_iter):
            # Mode 1: A[i, r, l] from X[n, i, j] B[j, r, l] C[n, r].
            rhs = np.einsum("nij,jrl,nr->irl", X, B, C).reshape(I, R * L)
            gram = np.einsum("jrl,jsm->rlsm", B, B) * (C.T @ C)[:, None, :, None]
            A = np.linalg.solve(gram.reshape(R * L, R * L), rhs.T).T.reshape(I, R, L)
            rhs = np.einsum("nij,irl,nr->jrl", X, A, C).reshape(J, R * L)
            gram = np.einsum("irl,ism->rlsm", A, A) * (C.T @ C)[:, None, :, None]
            B = np.linalg.solve(gram.reshape(R * L, R * L), rhs.T).T.reshape(J, R, L)
            S = np.einsum("irl,jrl->rij", A, B).reshape(R, -1)
            C = ridge_coefficients(S, X.reshape(N, -1), self.ridge)
            err = np.linalg.norm(X.reshape(N, -1) - C @ S) / norm_x
            if abs(prev - err) < self.tol:
                break
            prev = err
        return A, B, err

    def fit(self, X, y=None):
        X = X.astype(np.float64)
        self.x_mean = X.mean(axis=0)
        Xc = X - self.x_mean
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.restarts):
            A, B, err = self._als(Xc, rng)
            if best is None or err < best[2]:
                best = (A, B, err)
        A, B, self.fit_error = best
        W, U, V = [], [], []
        for r in range(self.n_blocks):
            S = A[:, r, :] @ B[:, r, :].T
            S /= np.linalg.norm(S)
            u, _, vt = np.linalg.svd(S, full_matrices=False)
            W.append(S)
            U.append(u[:, : self.rank])
            V.append(vt[: self.rank].T)
        self.W = np.stack(W)
        self.U = U
        self.V = V
        return self

    def scores(self, X):
        X = X.astype(np.float64) - self.x_mean
        S = self.W.reshape(self.n_blocks, -1)
        return ridge_coefficients(S, X.reshape(X.shape[0], -1), self.ridge)
