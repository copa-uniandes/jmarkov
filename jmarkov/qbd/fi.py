# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 11:09:45 2026

@author: User
"""
import numpy as np

from jmarkov.qbd.fstat import stat
from jmarkov.qbd.eg import eg

def fi(A0, A1, A2, nargout = 3, shift = True, technique = 'Natural', MaxNumIt = 10000, Verbose = 0, RAPComp = 0):
    #QBD_FI(A0, A1, A2, nargout, shift, technique)
    # Default settings

    m=A1.shape[0]
    StartValue = np.zeros((m,m)) 
    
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
        
    # Check whether G is known explicitly -> eg 
    G, R ,U = eg(A0, A1, A2, 1, 3, 1)
    if len(G) > 0:
        return G, R, U
           
    numit=0
    check=1
    G = StartValue
    
    #Techniques
    
    #Shift_1
    
    if shift == True:
        theta = stat(A0 + A1 + A2) 
        drift = theta @ np.sum(A0, axis = 1) - theta @ np.sum(A2, axis = 1)
        if drift < 0:
            if nargout > 1 or Verbose > 0:
                A2_old = A2
            A2 = A2 - np.ones((m, 1)) @ (theta @ A2) 
            A1 = A1 + np.ones((m, 1)) @ (theta @ A0)
        else:
            uT = np.ones((1,m)) / m
            A1_old = A1
            if nargout > 2 or Verbose > 0:
                A0_old = A0
            A0 = A0 - np.sum(A0, axis = 1, keepdims=True) @ uT
            A1 = A1 + np.sum(A2, axis = 1, keepdims=True) @ uT
    
    #end Shift_1
    
    #Natural
    if technique == 'Natural':
        while check > (10**(-14)) and numit < MaxNumIt:
            Gold = G
            G = (A2 @ G + A1) @ G + A0
            check = np.linalg.norm(G - Gold, ord=np.inf)
            numit += 1
            
            #check 'Verbose'
            if Verbose > 0:
                if numit % Verbose == 0:
                    print(f'Check after {numit} iterations: {check}')
        
    #end Natural
    
    #Traditional
    if technique == 'Traditional':
        invA1 = np.linalg.inv(np.eye(m) - A1)
        while check > (10**(-14)) and numit < MaxNumIt:
            Gold = G
            G = invA1 @ (A0 + A2 @ (G @ G))
            check = np.linalg.norm(G - Gold, ord=np.inf)
            numit += 1
            
            if Verbose > 0:
                if numit % Verbose == 0:
                    print(f'Check after {numit} iterations: {check}')
        
    #end Traditional
    
    #U-Based
    if technique == 'U-Based':
        while check > (10**(-14)) and numit < MaxNumIt:
            Gold = G
            G = np.linalg.inv(np.eye(m) - A1 - A2 @ G) @ A0
            check = np.linalg.norm(G - Gold, ord=np.inf)
            numit += 1
            
            #check 'Verbose'
            if Verbose > 0:
                if numit % Verbose == 0:
                    print(f'Check after {numit} iterations: {check}')
        
    #end U-Based
    
    #Shift_2

    if shift == True:
        if drift < 0:
            if nargout > 1 or Verbose > 0:
                A1 = A1 - np.ones((m,1)) @ theta @ A0 
                A2 = A2_old 
        else:
            G = G + np.ones((m,1)) @ uT
            if nargout > 1 or Verbose > 0:
                A1 = A1 - np.sum(A2, axis = 1, keepdims=True) @ uT 
            if nargout > 2 or Verbose > 0:
                A0 = A0_old 
                
    #end Shift_2
    
    #Matrix G
    
    if Verbose > 0:
        print(f'G: {G}')
        print(f'A0 + (A1 + A2 @ G) @ G: {A0 + (A1 + A2 @ G) @ G}')
        res_norm = np.linalg.norm(G - A0 - (A1 + A2 @ G) @ G, ord = np.inf)
        print(f"Final Residual Error for G: {res_norm}")
        
    if numit == MaxNumIt:
        print(f"Warning: Maximum Number of Iterations {numit} reached")
    
    #Compute R
        
    if nargout > 1:
        R = A2 @ np.linalg.inv(np.eye(m) - (A1 + A2 @ G))
        if Verbose > 0:
            res_norm = np.linalg.norm(R - A2 - R @ (A1 + R @ A0), ord=np.inf)
            print(f"Final Residual Error for R: {res_norm}")
    
    #Compute U

    if nargout > 2:
        U = A1 + R @ A0
        if Verbose > 0:
            res_norm = np.linalg.norm(U - A1 - A2 @ np.linalg.inv(np.eye(m) - U) @ A0, ord=np.inf)
            print(f"Final Residual Error for U: {res_norm}")
        if continues == 1:
            U = lamb * (U - np.eye(m))
    
    return G, R, U
        
        