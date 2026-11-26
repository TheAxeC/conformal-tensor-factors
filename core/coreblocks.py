"""Block-term model with a per-sample core: X_n = sum_r A_r G_{n,r} B_r^T.

A_r (I x L) and B_r (J x L) have orthonormal columns and G_{n,r} is an L x L core per sample and block,
so each block gives a sample a vector score (the L*L entries of its core). The gauge is the block order
and, inside each block, the rotations A_r -> A_r Q, B_r -> B_r P, G -> Q^T G P, which change every core
entry while leaving the block's column and row subspaces and the singular values of each core unchanged.
Fitted by alternating least squares from a random start.
"""

import numpy as np


def _orthonormal(M):
    q, r = np.linalg.qr(M)
    return q, r


class CoreBlocks:
    def __init__(self, n_blocks, rank, n_iter=200, tol=1e-8, restarts=3, seed=0, ridge=1e-2):
        self.n_blocks = n_blocks
        self.rank = rank
        self.ridge = ridge
        self.n_iter = n_iter
        self.tol = tol
        self.restarts = restarts
        self.seed = seed

    def _design(self, A, B):
        """Columns vec(A_r e_a e_b^T B_r^T) for every block r and core entry (a, b)."""
        cols = np.einsum("ira,jrb->rabij", A, B)
        return cols.reshape(-1, A.shape[0] * B.shape[0])

    def _cores(self, Xflat, A, B):
        """Ridge least squares for the cores.

        The ridge term keeps two nearly collinear blocks from fitting large cores that cancel (the
        degenerate solutions of block-term ALS); it is scaled to the design's mean eigenvalue.
        """
        M = self._design(A, B)
        gram = M @ M.T
        lam = self.ridge * np.trace(gram) / gram.shape[0]
        G = np.linalg.solve(gram + lam * np.eye(gram.shape[0]), M @ Xflat.T).T
        return G.reshape(Xflat.shape[0], self.n_blocks, self.rank, self.rank)

    def _als(self, X, rng):
        N, I, J = X.shape
        R, L = self.n_blocks, self.rank
        A = np.stack([np.linalg.qr(rng.standard_normal((I, L)))[0] for _ in range(R)], axis=1)
        B = np.stack([np.linalg.qr(rng.standard_normal((J, L)))[0] for _ in range(R)], axis=1)
        Xflat = X.reshape(N, -1)
        norm_x = np.linalg.norm(Xflat)
        prev = np.inf
        for _ in range(self.n_iter):
            G = self._cores(Xflat, A, B)
            # Mode 1: X_n ~ A_stack Z_n with Z_n rows (r, a) = (G_{n,r} B_r^T)[a, :].
            Z = np.einsum("nrab,jrb->nraj", G, B).reshape(N, R * L, J)
            rhs = np.einsum("nij,nkj->ik", X, Z)
            gram = np.einsum("nkj,nmj->km", Z, Z)
            A = np.linalg.solve(gram, rhs.T).T.reshape(I, R, L)
            Z = np.einsum("nrab,ira->nrbi", G, A).reshape(N, R * L, I)
            rhs = np.einsum("nij,nki->jk", X, Z)
            gram = np.einsum("nki,nmi->km", Z, Z)
            B = np.linalg.solve(gram, rhs.T).T.reshape(J, R, L)
            for r in range(R):
                A[:, r, :] = _orthonormal(A[:, r, :])[0]
                B[:, r, :] = _orthonormal(B[:, r, :])[0]
            G = self._cores(Xflat, A, B)
            recon = np.einsum("nrab,ira,jrb->nij", G, A, B).reshape(N, -1)
            err = np.linalg.norm(Xflat - recon) / norm_x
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
        self.A = [A[:, r, :] for r in range(self.n_blocks)]
        self.B = [B[:, r, :] for r in range(self.n_blocks)]
        self.U, self.V = self.A, self.B
        self.W = np.stack([a @ b.T / np.sqrt(self.rank) for a, b in zip(self.A, self.B)])
        return self

    def cores(self, X):
        X = X.astype(np.float64) - self.x_mean
        A = np.stack(self.A, axis=1)
        B = np.stack(self.B, axis=1)
        return self._cores(X.reshape(X.shape[0], -1), A, B)


def procrustes(model, ref, k, l):
    """Rotations Q, P mapping block k of model onto block l of ref: A_k Q ~ A_l, B_k P ~ B_l."""
    u, _, vt = np.linalg.svd(model.A[k].T @ ref.A[l])
    Q = u @ vt
    u, _, vt = np.linalg.svd(model.B[k].T @ ref.B[l])
    P = u @ vt
    return Q, P
