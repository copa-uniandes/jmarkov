# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 09:56:18 2026

@author: User
"""

import numpy as np
from scipy.linalg import qz
from scipy.linalg import schur
import scipy
from scipy.linalg import lapack

from jmarkov.qbd.hess_pair_py import hess_pair

def nisylvest(A, B, C, D):

    #This function solves the equation AXB+CX=D
    #Using a complex schur and a hessenberg-triangular decomposition

    LBAR, NBAR, Q, Z = qz(A, C, output='real')
    W = Q.T
    V = Z
    
    T, U = schur(B, output='complex')
    
    F = W @ D @ U
    
    n=(F.shape[1])
    Y = np.empty((n, n), dtype=complex)
    tempmat=np.zeros((n,n), dtype=complex) 
    for k in range(n):
        if k==0:
            temp = F[:, k]
        else:
            tempmat[:, k - 1] = -LBAR @ Y[:, k - 1]
            temp = F[:, k] + np.sum(tempmat[:, :k] * np.kron(np.ones((n, 1)),T[:k, k].reshape(1, -1)),axis=1)
        Y[:, k] = np.linalg.solve(NBAR + T[k, k] * LBAR, temp) 
        #Checks that NBAR + T[k, k] * LBAR is a hessenberg
        #Matrix and quickly reduces it to a triangular one which is 
        #Solved by backward substitution (TEST 6)
    X = np.real(V @ Y @ U.conj().T)
    
    return X
            
    
    