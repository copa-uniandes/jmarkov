# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 12:48:01 2026

@author: User
"""

import numpy as np 

def stat(A):
    
    # STAT(A) calculates a stationary distribution of a stochatic matrix A, i.e. a
    # left eigenvector corresponding to eigenvalue 1 with nonnegative elements
    # summing to one.
 
    # Last modification: 7th March 1997

    
    S = A.shape[0] 
    e = np.ones((S, 1)) 
    B = np.hstack((A - np.eye(S), e)) 
    y = np.hstack((np.zeros((1, S)), np.array([[1]]))) 
    
    K = np.linalg.lstsq(B.T, y.T, rcond=None)[0].T 
    
    return K
    
