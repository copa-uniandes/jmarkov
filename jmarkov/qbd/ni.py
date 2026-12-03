# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 09:13:49 2026

@author: User
"""

import numpy as np
from scipy.linalg import solve, solve_sylvester
from scipy.sparse.linalg import LinearOperator, gmres

from jmarkov.qbd.fstat import stat
from jmarkov.qbd.eg import eg
from jmarkov.qbd.nisylvest import nisylvest

def ni(A0, A1, A2, nargout = 3, technique = 'Sylvest', MaxNumIt = 50, Verbose = 0, RAPComp = 0):
    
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
    
    #Star NI
    
    m=A1.shape[0]
    R = np.zeros((m,m)) 
    check = 1
    numit = 0
    
    while (check > 10**(-12)) and (numit < MaxNumIt):
        numit += 1
        if numit == 1:
            #R=0
            Yk = A2 @ np.linalg.inv(np.eye(m) - A1)
        else:
            if technique == 'Estimat':
                FRk = (A2 + R @ (A1 - np.eye(m) + R @ A0))
                Zk = FRk @ np.linalg.inv(np.eye(m) - A1)
                Yk = FRk + Zk @ A1 + (R @ Zk + Zk @ R) @ A0
                #Control C and D
                C = []
                D = []
            else:
                D = -(A2 + R @ (A1 - np.eye(m) + R @ A0))
                C = A1 + R @ A0 - np.eye(m)
                #Solve R*Yk*A0+Yk*C=D
                if technique == 'Sylvest':
                    Yk = nisylvest((A0.T),(R.T),(C.T),(D.T))
                    Yk = Yk.T
                else:
                    #Yk = np.linalg.inv(np.kron(A0.T, R) + np.kron(C.T, np.eye(m))) @ D.reshape(m**2, 1)

                    #comprobar tamaños
                    #print("A0:", type(A0), A0.dtype, A0.ndim, A0.shape)
                    #print("R :", type(R),  R.dtype,  R.ndim,  R.shape)
                    #print("C :", type(C),  C.dtype,  C.ndim,  C.shape)

                    #print("A0[0,0]:", type(A0[0,0]))
                    #print("R[0,0]:", type(R[0,0]))
                    #print("C[0,0]:", type(C[0,0]))

                    #M = np.kron(A0.T, R) + np.kron(C.T, np.eye(m))
                    #Yk = np.linalg.inv(M) @ D.reshape(m**2, 1, order='F')
                    #Yk = Yk.reshape(m, m, order='F')

                    def matvec(x):
                        Y = x.reshape((m, m), order='F')
                        Z = R @ Y @ A0 + Y @ C
                        return Z.reshape(m * m, order='F')
                    
                    M = LinearOperator(
                        (m * m, m * m),
                        matvec=matvec,
                        dtype=np.float64
                    )

                    b = D.reshape(m * m, order='F')

                    y, info = gmres(M, b)

                    if info != 0:
                        raise RuntimeError(f"GMRES did not converge: info={info}")

                    Yk = y.reshape((m, m), order='F')
                                    
        R = R + Yk
        check = np.linalg.norm(Yk, ord = np.inf)
        if Verbose == 1:
            print(f'Check after {numit} iterations: {check}')
            print(f'Yk: {Yk}')

    if len(C) > 0:
        del C
    if len(D) > 0:
        del D
    if len(Yk) > 0:
        del Yk

    if (numit == MaxNumIt) and (check > 10**(-12)):
        print(f'WARNING: Maximum Number of Iterations {numit} reached ')
    
    #Compute G
    G = np.linalg.inv(np.eye(m) - (A1 + R @ A0)) @ A0
    
    if Verbose == 1:
        res_norm = np.linalg.norm(G - A0 - (A1 + A2 @ G) @ G, ord = np.inf)
        print(f"Final Residual Error for G: {res_norm}")
    
    #R
    if nargout > 1:
        if Verbose == 1:
            res_norm = np.linalg.norm(R-A2-R@(A1+R@A0), ord=np.inf)
            print(f"Final Residual Error for R: {res_norm}")

    #U
    if nargout > 2:
        U = A1 + R @ A0
        if Verbose == 1:
            res_norm = np.linalg.norm(U - A1 - A2 @ np.linalg.inv(np.eye(m)-U) @ A0, ord=np.inf)
            print(f"Final Residual Error for U: {res_norm}")
        if continues == 1:
            U = lamb * (U - np.eye(m))

    return G, R, U
    
                
            
        
    
    

