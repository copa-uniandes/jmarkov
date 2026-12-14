# -*- coding: utf-8 -*-
"""
Created on Mon Aug 31 10:15:15 2026

@author: User
"""

import numpy as np
from scipy.linalg import qz, schur


def hess_pair(A, C):
    """
    Reduces the matrix pair (A, C) to Hessenberg-triangular form,
    equivalent to [LBAR,NBAR,W,V] = hess(A,C) in MATLAB.

    Returns LBAR (upper Hessenberg), NBAR (upper triangular),
    and orthogonal matrices W and V such that:
    
        A = W @ LBAR @ V.T
        C = W @ NBAR @ V.T
    """
    n = A.shape[0]
    A = A.copy().astype(float)
    C = C.copy().astype(float)

    Q, R = np.linalg.qr(C)
    A = Q.T @ A
    C = R.copy()
    W = Q.copy()
    V = np.eye(n)

    for j in range(n - 2):
        for i in range(n - 1, j + 1, -1):
            a, b = A[i - 1, j], A[i, j]
            r = np.hypot(a, b)
            if r == 0:
                c, s = 1.0, 0.0
            else:
                c, s = a / r, b / r
            G = np.array([[c, s], [-s, c]])
            A[[i - 1, i], :] = G @ A[[i - 1, i], :]
            C[[i - 1, i], :] = G @ C[[i - 1, i], :]
            W[:, [i - 1, i]] = W[:, [i - 1, i]] @ G.T

            a2, b2 = C[i, i], C[i, i - 1]
            r2 = np.hypot(a2, b2)
            if r2 == 0:
                c2, s2 = 1.0, 0.0
            else:
                c2, s2 = a2 / r2, b2 / r2
            G2 = np.array([[c2, s2], [-s2, c2]])
            C[:, [i - 1, i]] = C[:, [i - 1, i]] @ G2.T
            A[:, [i - 1, i]] = A[:, [i - 1, i]] @ G2.T
            V[:, [i - 1, i]] = V[:, [i - 1, i]] @ G2.T

    return A, C, W, V