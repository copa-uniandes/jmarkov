# -*- coding: utf-8 -*-
"""
Created on Sun Aug 16 17:16:23 2026

@author: User
"""

import numpy as np

from jmarkov.qbd.fstat import stat
from jmarkov.qbd.eg import eg

def lr(A0, A1, A2, nargout = 3, shift = True, MaxNumIt = 50, Verbose = 0, RAPComp = 0):
    # Default settings 
    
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
    
    #Start LR
    m=A1.shape[0]
    
    #Shift
    
    if shift == True:
        theta = stat(A0 + A1 + A2) 
        drift = theta @ np.sum(A0, axis = 1) - theta @ np.sum(A2, axis = 1)
        if drift < 0: # MC is transient -> use the dual MC
            if nargout > 1 or Verbose == 1:
                A2_old = A2
            A2 = A2 - np.ones((m, 1)) @ (theta @ A2)
            A1 = A1 + np.ones((m, 1)) @ (theta @ A0)
        else:
            uT = np.ones((1,m)) / m
            #A1_old = A1
            if nargout > 2 or Verbose == 1: 
                A0_old = A0
            A0 = A0 - np.sum(A0, axis = 1, keepdims=True) @ uT
            A1 = A1 + np.sum(A2, axis = 1, keepdims=True) @ uT
    
    #end Shift
    
    #Start of logaritmic reduction
    
    B2 = np.linalg.inv(np.eye(m) - A1)
    B0 = B2 @ A2
    B2 = B2 @ A0
    
    if nargout <= 1 and Verbose != 1:
        #A1 and A2 only needed to compute R, U
        del A1
        del A2
    
    G = B2
    PI = B0
    check = 1
    numit = 0
    
    while check > (10**(-14)) and numit < MaxNumIt:
        A1_star = B2 @ B0 + B0 @ B2
        A0_star = B0 @ B0
        A2_star = B2 @ B2
        B0 = np.linalg.inv(np.eye(m)-A1_star)
        B2 = B0 @ A2_star
        B0 = B0 @ A0_star
        G = G + PI @ B2
        PI = PI @ B0
        check = min(np.linalg.norm(B0, ord=np.inf), np.linalg.norm(B2, ord=np.inf))
        numit += 1
        if Verbose == 1:
            print(f'Check after {numit} iterations: {check}')
    
    if numit == MaxNumIt:
        print(f'WARNING: Maximum Number of Iterations {numit} reached ')
    
    del PI
    del A0_star
    del A1_star
    del A2_star
    del B0
    del B2
    
    #Shift_2

    if shift == True:
        if drift < 0: #transient
            if nargout > 1 or Verbose ==1 :
                A1 = A1 - np.ones((m,1)) @ theta @ A0 
                A2 = A2_old 
        else: #pos recurrent
            G = G + np.ones((m,1)) @ uT
            if nargout > 1 or Verbose == 1:
                A1 = A1 - np.sum(A2, axis = 1, keepdims=True) @ uT 
            if nargout > 2 or Verbose == 1:
                A0 = A0_old

    #end Shift_2
    
    if Verbose == 1:
        res_norm = np.linalg.norm(G - A0 - (A1 + A2 @ G) @ G, ord = np.inf)
        print(f'Final Residual Error for G: {res_norm}')
    
    #Compute R
        
    if nargout > 1:
        R = A2 @ np.linalg.inv(np.eye(m)-(A1 + A2 @ G))
        if Verbose == 1:
            res_norm = np.linalg.norm(R-A2-R@(A1+R@A0), ord=np.inf)
            print(f'Final Residual Error for R: {res_norm}')
    
    #Compute U

    if nargout > 2:
        U = A1 + R @ A0
        if Verbose == 1:
            res_norm = np.linalg.norm(U - A1 - A2 @ np.linalg.inv(np.eye(m)-U) @ A0, ord=np.inf)
            print(f'Final Residual Error for U: {res_norm}')
        if continues == 1:
            U = lamb * (U - np.eye(m))
    
    return G, R, U

        