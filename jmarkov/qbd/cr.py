# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 10:56:52 2026

@author: User
"""

import numpy as np

from jmarkov.qbd.fstat import stat
from jmarkov.qbd.eg import eg

def cr(A0, A1, A2, nargout = 3, technique = 'Shift', MaxNumIt = 50, Verbose = 0, RAPComp = 0):
    
    if not RAPComp:
        # Convert to discrete time problem, if needed
        m = A1.shape[0]  
        continues = 0
        if np.trace(A1) < 0: 
            continues = 1
            lamb = max(-np.diag(A1)) 
            A0 = A0 / lamb
            A1 = A1 / lamb + np.eye(m) 
            A2 = A2 / lamb
        
    else:
        # Convert to discrete time problem - uniformization
        m=A1.shape[0]
        continues = 1 
        lamb = max(-np.diag(A1))
        A0 = A0 / lamb
        A1 = A1 / lamb + np.eye(m)
        A2 = A2 / lamb
    
    # Check whether G is known explicitly -> QBD_EG 
    G, R, U = eg(A0, A1, A2, 1, 3, 1)
    if len(G) > 0:
        return G, R, U
    
    #CR
    
    #Shift technique
    if technique == 'Shift':
        theta = stat(A0 + A1 + A2) 
        drift = theta @ np.sum(A0, axis = 1) - theta @ np.sum(A2, axis = 1)
        if drift < 0:
            if nargout > 1 or Verbose == 1:
                A2_old = A2
            A2 = A2 - np.ones((m, 1)) @ (theta @ A2) 
            A1 = A1 + np.ones((m, 1)) @ (theta @ A0)
        else:
            uT = np.ones((1,m)) / m
            if nargout > 2 or Verbose == 1:
                A0_old = A0
            A0 = A0 - np.sum(A0, axis = 1, keepdims=True) @ uT
            A1 = A1 + np.sum(A2, axis = 1, keepdims=True) @ uT
    
    #Start of Cyclic Reduction (Basic)
    
    A=A1
    B=A2
    C=A0
    if nargout <= 1 and Verbose != 1:
        del A1
        del A2
    
    A_hat = A
    check=1
    numit=0
    while (check > 10**(-14)) and (numit < MaxNumIt):
        A_temp = np.linalg.inv(np.eye(m) - A)
        BA_temp = B @ A_temp
        A_temp = C @ A_temp
        A_hat = A_hat + BA_temp @ C
        A = A + BA_temp @ C + A_temp @ B
        B = BA_temp @ B
        C = A_temp @ C
        numit += 1
        check = min(np.linalg.norm(B, ord = np.inf), np.linalg.norm(C, ord = np.inf))
        if Verbose == 1:
            print(f'Check after {numit} iterations: {check}')
    if (numit == MaxNumIt) and (check > 10**(-14)):
        print(f'WARNING: Maximum Number of Iterations {numit} reached')
    del A_temp
    del BA_temp
    del A
    del B
    del C
    G = np.linalg.inv(np.eye(m) - A_hat) @ A0
    del A_hat
    
    if technique == 'Shift':
        if drift < 0:
            if nargout > 1 or Verbose == 1:
                A1 = A1 - np.ones((m,1)) @ theta @ A0 
                A2 = A2_old #volver a A2 original
        else:
            G = G + np.ones((m,1)) @ uT
            if nargout > 1 or Verbose == 1:
                A1 = A1 - np.sum(A2, axis = 1, keepdims=True) @ uT 
            if nargout > 2 or Verbose == 1:
                A0 = A0_old 
    
    #Matrix G
    
    if Verbose > 0:
        res_norm = np.linalg.norm(G - A0 - (A1 + A2 @ G) @ G, ord = np.inf)
        print(f"Final Residual Error for G: {res_norm}\n")
    
    #Compute R
        
    if nargout > 1:
        R = A2 @ np.linalg.inv(np.eye(m)-(A1 + A2 @ G))
        if Verbose == 1:
            res_norm = np.linalg.norm(R - A2 - R @ (A1 + R @ A0), ord=np.inf)
            print(f'Final Residual Error for R: {res_norm}\n')
    
    #Compute U

    if nargout > 2:
        U = A1 + R @ A0
        if Verbose == 1:
            res_norm = np.linalg.norm(U - A1 - A2 @ np.linalg.inv(np.eye(m) - U) @ A0, ord=np.inf)
            print(f'Final Residual Error for U: {res_norm}\n')
        if continues == 1:
            U = lamb * (U - np.eye(m))
    
    return G, R, U
        

    
    
    