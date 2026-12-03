# -*- coding: utf-8 -*-
"""
Created on Mon Aug  3 15:37:19 2026

@author: User
"""

import numpy as np 

from jmarkov.qbd.fstat import stat

def pi(B0,B1,R, Boundary, MaxNumComp = 500, Verbose = 0, RAPComp = 0):
    
    #Defalut settings
    if Boundary is None:
        Boundary = np.empty((0, B0.shape[1]))
    
    m=R.shape[0]
    
    #Convert to discrete time problem, if needed
    
    if np.trace(B1) < 0 or RAPComp > 0: #options['RAPComp']
        lamb = max(-np.diag(B1))
        if len(Boundary) > 0:
            mb = B1.shape[0]
            lamb = max(lamb, np.max(-np.diag(Boundary[mb:, :])))
            #desde fila mb y odsas las columnas
            Boundary = Boundary / lamb
            Boundary[mb:, :] = Boundary[mb:, :] + np.eye(m)
            B1 = B1 / lamb + np.eye(mb)
        else:
            B1 = B1 / lamb + np.eye(m)
        B0 = B0 / lamb
    
    temp = np.linalg.inv(np.eye(m) - R)
    
    if np.any(temp < -100 * np.finfo(float).eps):
        
        return print(f"MATLAB:QBD_pi:InvalidRInput ','...",
        f"The spectral radius of R is not below 1: QBD is not pos. recurrent")
    
    if len(Boundary) <= 0:
        pi = stat(B1 + R @ B0) #compute pi_0
        pi = pi / (pi @ temp @ np.ones((m,1))) #normalize pi_0
        sum_pi = np.sum(pi)
        numit = 0 
        while (sum_pi < 1 - 10**(-10)) and (numit < 1+ MaxNumComp):
        
            new_row = pi[numit, :] @ R
            pi = np.vstack((pi, new_row)) 
            numit += 1
            sum_pi = sum_pi + np.sum(pi[numit, :])
            
            if Verbose > 0:
                if (numit % Verbose == 0):
                    print(f'Accumulated mass after {numit} iterations: {sum_pi}\n')
        
        if pi.ndim == 1:
            pi = pi.reshape((1, -1), order='F')
        else:
            pi = pi.T.reshape((1, -1), order='F')
    else:
        mb = B1.shape[0]
        
        pi_0 = stat(np.hstack((np.vstack((B1, B0)), Boundary))) 
        pi_0 = pi_0 / (pi_0[:, :mb] @ np.ones((mb,1)) + pi_0[:, mb:] @ temp @ np.ones((m,1))) #normalize
        pi = pi_0[:, mb:]
        pi_0 = pi_0[:, :mb]
        sum_pi = np.sum(pi_0) + np.sum(pi)
        numit = 0
        while (sum_pi < 1 - 10**(-10)) and (numit < MaxNumComp - 1):
            pi = np.vstack((pi, (pi[numit, :] @ R).reshape(1, m))) 
            numit += 1
            sum_pi = sum_pi + np.sum(pi[numit, :])
            if (Verbose != 0) and (numit % Verbose == 0):
                print(f'Accumulated mass after {numit} iterations: {sum_pi}\n')
        
        pi = np.hstack((np.asarray(pi_0).ravel(), np.asarray(pi).ravel(order='C'))).reshape(1, -1)
        numit += 1
        
    if numit == MaxNumComp:
        print(f'WARNING: Maximum Number of Components {numit - 1} reached ')
    
    return pi
    




        
        
                
            
        
        
            

        
            
    