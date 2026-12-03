# -*- coding: utf-8 -*-
"""
Created on Mon Aug 17 11:54:41 2026

@author: User
"""

import numpy as np
from scipy.linalg import orth
from scipy.linalg import schur
import scipy.linalg as la

from jmarkov.qbd.eg import eg
from jmarkov.qbd.fstat import stat

def iss(A0, A1, A2, nargout = 3, technique = 'Schur', MaxNumIt = 50, Verbose = 0, RAPComp = 0):
    #Default options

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
    
    epsilon = 10 ** (-12)
    f = 2 
    m=A1.shape[0]
    
    #STEPS
    
    # Step 1, F(z)=zD(z)-N(z), with A(z) = D^(-1)(z)N(z)
    # For QBD: A(z) is a polynomial matrix in z with degree f. Thus, D(z)=I
    theta = stat(A0 + A1 + A2)
    drift=theta @ np.sum(A0, axis = 1) - theta @ np.sum(A2, axis = 1)

    #initialize F
    
    F = []
    F.append(-A0)
    F.append(np.eye(m) - A1)
    F.append(-A2)
    
    #Step 2
    
    #initialize H
    H = np.empty((1, f + 1), dtype=object)
    for i in range(f+1):
        
        H[0, i] = np.zeros((m, m))
   
    for i in range(f+1):
        temp_1 = np.array([1, -1])
        temp_2 = np.array([1, 1])   
        con_1 = np.array([1.0])
        con_2 = np.array([1.0])
        
        for j in range(f - i):
            con_1 = np.convolve(con_1, temp_1)

        for j in range(i):
            con_2 = np.convolve(con_2, temp_2)

        contrib = np.convolve(con_1, con_2)
        con_1 = con_1.reshape(1, -1)
        con_2 = con_2.reshape(1, -1)
        contrib = contrib.reshape(1, -1)
        for j in range(f + 1):
            H[0, j] += contrib[0, j] * F[i]
            
    #clear F
    del F 
    
    #Step 3
    if np.abs(np.linalg.det(H[0, f])) < 1e-10: #to take into account numerical errors
        print(f"WARNING: The matrix in H[0, {f}] has a determinant of zero (or almost zero).")
    else:
        H[0, f] = np.linalg.inv(H[0, f])
        
    #initialize hat_H
    hat_H = np.empty((1, f), dtype=object)
    for i in range(f):
        hat_H[0, i] = H[0, f] @ H[0, i]
    
    #Step 4, y, xT
     
    y = np.vstack((np.ones((m, 1)), np.zeros((m * (f - 1), 1))))
    
    x0_T = np.linalg.lstsq(np.hstack((hat_H[0, 0], np.ones((m, 1)))).T, np.hstack((np.zeros(m), 1.0)), rcond=None)[0].reshape(1, m)
    x_T = np.zeros((1, f * m))
    for i in range(f - 1):
        x_T[0, i*m:(i+1)*m] = x0_T @ hat_H[0, i + 1]

    x_T[0, (f-1)*m:f*m] = x0_T
    
    #Step 5, E_m in Zold
    
    Zold = np.zeros((m*f, m*f))
    for i in range(f - 1):
        Zold[i*m:(i+1)*m, (i+1)*m:(i+2)*m] = np.eye(m)
        
    for i in range(f):
        Zold[m*(f-1):m*f, i*m:(i+1)*m] = -hat_H[0, i]
    
    y = y/(x_T @ y)
    Zold = Zold - np.sign(drift) * (y @ x_T)
    
    if (technique == 'Schur') and (not hasattr(la, 'schur')):
        #Step 6, classic matrix sign function algorithm
        if technique == 'Schur':
            print(f"Ordschur not supported by current MATLAB version\n")
            print(f"An automatic switch is performed to the MSignBalzer Mode\n")
        
        numit = 0
        check = 1

        while check > epsilon and numit < MaxNumIt:
            numit += 1

            if technique == 'MSignStandard':
                determ = 1/2

            else:
                #'MSignBalzer' or switched from 'Schur' Mode
                determ = (1 + np.abs(np.linalg.det(Zold)) ** (1 / (m * f))) ** (-1)
                determ = min(determ, 1 - 10**(-3))

            Z_new = determ * Zold + (1 - determ) * np.linalg.inv(Zold)
            check = np.linalg.norm(Z_new - Zold, 1) / np.linalg.norm(Zold, 1)

            if Verbose == 1:
                print(f'Check after {numit} iterations: {check}')
            Zold = Z_new

        if numit == MaxNumIt and check > epsilon:
            print(f'WARNING: Maximum Number of Iterations {numit} reached: T may not have m columns')

        #Step 7
        #computes an orthonormal basis for the column space of the matrix

        T = orth(Z_new - np.eye(m * f))
    else: 
        #Theorem 7 (Akar, Oguz, Sohraby -- SM 2000)
        #eigenvalues in the left half-plane come first, and then keeping the first m Schur vectors
        
        D, T = schur(Zold)
        D, T, sdim = schur(Zold, output='real', sort='lhp')
        T = T[:, :m]
    
    # Step 8
    G = (T[:m, :] + T[m:2*m, :]) @ np.linalg.inv(T[:m, :] - T[m:2*m, :])
    
    if Verbose == 1:
        res_norm = np.linalg.norm(G - A0 - (A1 + A2 @ G ) @ G, ord = np.inf)
        print(f'Final Residual Error for G: {res_norm}\n')
    
    #Compute R
        
    if nargout > 1:
        R = A2 @ np.linalg.inv(np.eye(m)-(A1 + A2 @ G))
        if Verbose == 1:
            res_norm = np.linalg.norm(R-A2-R@(A1+R@A0), ord=np.inf)
            print(f'Final Residual Error for R: {res_norm}\n')
    
    #Compute U

    if nargout > 2:
        U = A1 + R @ A0
        if Verbose == 1:
            res_norm = np.linalg.norm(U - A1 - A2 @ np.linalg.inv(np.eye(m)-U) @ A0, ord=np.inf)
            print(f'Final Residual Error for U: {res_norm}\n')
        if continues == 1:
            U = lamb * (U - np.eye(m))
   
    return G, R, U        

            