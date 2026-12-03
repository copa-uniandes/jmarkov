# -*- coding: utf-8 -*-
"""
Created on Mon Jul 27 16:00:23 2026

@author: User
"""

import numpy as np

def caudal(A0, A1, A2, Dual = 1):
    
    #Parse optional parameters 
    
    if Dual == 1:
        #the dominant eigenvalue of the Ramaswami dual is
        # identical to the dominant eigenvalue of the process
        # where A2 and A0 are switched. ?!
        A2_old = A2
        A2 = A0
        A0 = A2_old
        
    eta_min = 0
    eta_max = 1
    eta = 1/2
    
    while eta_max - eta_min > 10**(-15):
        new_eta = np.max(np.linalg.eigvals(A2 + A1 * eta + A0 * (eta**2)))
        if new_eta > eta:
            eta_min = eta
        else:
            eta_max = eta
        eta = (eta_min + eta_max) / 2 
        
    return eta
        