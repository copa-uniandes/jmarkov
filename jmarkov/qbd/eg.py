# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 12:34:14 2026

@author: User
"""

import numpy as np

from jmarkov.qbd.fstat import stat
from jmarkov.qbd.caudal import caudal

def eg(A0, A1, A2, optVerbose=1, nargout_caller=3, Dual=1):
    
    #QBD_EG determines G directly if rank(A0)=1 or rank(A2)=1 
    #Dual input is to use QBD_Caudal 
    
    G=[]
    R=[]
    U=[]
    
    m = A1.shape[0]
    theta = stat(A0 + A1 + A2) #from stat
    drift = (theta @ np.sum(A0, axis=1)) - (theta @ np.sum(A2, axis=1))
    
    if drift > 0:
        #pos recurrent case
        if np.linalg.matrix_rank(A0) == 1:

            #now locate the first active or non-zero row
            temp = np.where(np.sum(A0, axis = 1) >0 )[0][0] #suma cada fila de A0, clasifica las filas que son > 0 y luego toma el índice de la menor fila 
            beta = A0[temp] / np.sum(A0[temp])#se normaliza temp
            G = np.ones((m, 1)) * beta #!!!
            if nargout_caller > 1:

                R = A2 @ np.linalg.inv(np.eye(m)-(A1 + A2 @ G))
        elif np.linalg.matrix_rank(A2) == 1:

            eta = caudal(A0, A1, A2, Dual)
            R = A2 @ np.linalg.inv(np.eye(m) - A1 - eta * A0)
            G = np.linalg.inv(np.eye(m)-(A1 + R @ A0)) @ A0
    elif drift < 0:
        #transient case
        if np.linalg.matrix_rank(A2) == 1:

            alpha = A2 @ np.ones((m ,1))
            R = (alpha @ theta) / (theta @ alpha)
            G = np.linalg.inv(np.eye(m) - (A1 + R @ A0)) @ A0
        elif np.linalg.matrix_rank(A0) == 1:

            A0_hat = np.diag(1 / theta.ravel()) @ A2.T @ np.diag(theta.ravel()) #gracias chat
            A1_hat = np.diag(1 / theta.ravel()) @ A1.T @ np.diag(theta.ravel())
            A2_hat = np.diag(1 / theta.ravel()) @ A0.T @ np.diag(theta.ravel())
            eta_hat = caudal(A0_hat, A1_hat, A2_hat, Dual) #revisar!!!!
            G = np.diag(1 / theta.ravel()) @ (A2_hat @ (np.linalg.inv(np.eye(m) - A1_hat - eta_hat * A0_hat))).T @ np.diag(theta.ravel())
            
            if nargout_caller > 1:

                R = A2 @ np.linalg.inv(np.eye(m) - (A1 + A2 @ G))
                print(R.shape)
                print(R.dtype)
                print(np.max(np.abs(R)))
                print(np.linalg.norm(R, ord=np.inf))
    
    if len(R) > 0 and nargout_caller > 2:

        U = A1 + R @ A0
    
    if optVerbose == 1:

        if len(G) > 0:
            
            res_norm = np.max(np.sum(np.abs(G - A0 - ((A1 + A2 @ G) @ G)), axis=1))
            print(f'G: {G}')
            print(f'A0 + (A1 + A2 @ G) @ G: {A0 + (A1 + A2 @ G) @ G}')
            print(f'Final Residual Error for G: {res_norm}')
        if len(R) > 0 and nargout_caller > 1:

            res_norm = np.linalg.norm(R - A2 - R @ (A1 + R @ A0), ord =np.inf)
            print(f'Final Residual Error for R: {res_norm}')
        if len(U) > 0:
            
            res_norm = np.linalg.norm(U - A1 - A2 @ np.linalg.inv(np.eye(m) - U) @ A0, ord = np.inf)
            print(f'Final Residual Error for U: {res_norm}')
    
    return G, R, U



        
        
            
            
        
                   
                                       
                                      
    
            
            
    
    