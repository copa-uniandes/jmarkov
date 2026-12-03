# -*- coding: utf-8 -*-
"""
Created on Thu Jul 23 12:41:17 2026

@author: User
"""

import numpy as np 
from jmarkov.qbd.fstat import stat
from jmarkov.qbd.fi import fi
from jmarkov.qbd.pi import pi
from jmarkov.qbd.lr import lr
from jmarkov.qbd.iss import iss
from jmarkov.qbd.ni import ni
from jmarkov.qbd.cr import cr

def ctmapmap1(C0, C1, D0, D1, nargout=2, qbd = 'FI', shift = True, technique = 'Natural', maxnumcomp = 1000, verbose = 0, rapcomp = 0):
    #computes the  Sojourn time and Waiting time distribution of 
    #a continuous time MAP/MAP/1/FCFS queue
    
    #the nargout of the qbd is 2 if the nargout of the queue is 1 
    #the nargout of the qbd is 3 if the nargout of the queue is 2 
    
    if nargout == 1:
        nargout_qbd = 2
    elif nargout == 2:
        nargout_qbd = 3
        

    #Determine constants 
    
    ma=C0.shape[0]
    ms=D0.shape[0]
    mtot= ma * ms #integer multiplication
    
    #Test load of queue
    
    invC0 = np.linalg.inv(-C0)
    pi_a = stat(C1 @ invC0)
    lambdaa = np.sum(pi_a @ C1)
    invD0 = np.linalg.inv(-D0)
    pi_s = stat(D1 @ invD0)
    mu = np.sum(pi_s @ D1)
    
    load = lambdaa / mu
    #Check
    if load >= 1:
        print(f"ERROR: qctmapmap1: Load Exceeds One. The load of the system {load} exceeds one")
        ql ,soj_alpha, wait_alpha, Smat = None, None, None, None
        return ql, soj_alpha, wait_alpha, Smat
        
    #Compute Queue length
    #Compute classic QBD blocks A0, A1 and A2
    Am1 = np.kron(np.eye(ma), D1) # se calcula el producto Kroneker de ambas matrices
    A0 = np.kron(np.eye(ma),D0) + np.kron(C0,np.eye(ms))
    A1 = np.kron(C1, np.eye(ms))
    B0 = np.kron(C0, np.eye(ms))
    
    if qbd == 'FI':
        #QBD_FI(A0, A1, A2, nargout, shift, technique, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #technique: ['Traditional', 'Natural', 'U-Based', 'Shift Traditional', 'Shift Natural', 'Shift U-Based']
        G, R, U = fi(Am1, A0, A1, nargout_qbd,  shift, technique, maxnumcomp, verbose, rapcomp)
    elif qbd == 'LR':
        #QBD_LR(A0, A1, A2, nargout, shift, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #shift can be True or False
        G, R, U = lr(Am1, A0, A1, nargout_qbd, shift, maxnumcomp, verbose, rapcomp)
    elif qbd == 'IS':
        #QBD_IS(A0, A1, A2, nargout, technique, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #technique: 'MSignStandard', 'MSignBalzer', 'Schur'
        G, R, U = iss(Am1, A0, A1, nargout_qbd, technique, maxnumcomp, verbose, rapcomp)
    elif qbd == 'NI':
        #QBD_NI(A0, A1, A2, nargout, technique, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #technique: ['Sylvest', 'Estimat', 'U-DirectSum']
        G, R, U = ni(Am1, A0, A1, nargout_qbd, technique, maxnumcomp, verbose, rapcomp)
    else:
        #QBD_CR(A0, A1, A2, nargout, technique, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #technique: 'Basic', 'Shift'
        G, R, U = cr(Am1, A0, A1, nargout_qbd, technique, maxnumcomp, verbose, rapcomp)

    stv = pi(Am1, B0, R, None)

    ql = np.zeros((1, int(stv.shape[1]/mtot)))
    
    for i in range(ql.shape[1]):
        ql[0, i] = np.sum(stv[0, i*mtot:(i+1)*mtot])

    #Default
    soj_alpha = np.empty((1, 0))
    wait_alpha = np.empty((1, 0))
    Smat = np.empty((0, 0))

    # Compute Sojourn and Waiting time PH representation
    if nargout > 1:
        #Compute T directly
        Tnew = np.kron(np.eye(ma), D0) + np.linalg.inv(-U) @ np.kron(C1, D1)
        
        #Compute Smat
        
        theta_tot = np.kron(pi_a @ C1, pi_s / mu) / load
        #nonz = np.where(theta_tot > 0)[0]
        nonz = np.where(theta_tot.flatten() > 0)[0]
        theta_tot_red = theta_tot[nonz[0]] #!!!!REVISAR
        Tnew = Tnew[:, nonz] #revisar
        Tnew = Tnew[nonz, :]
        Smat = np.linalg.inv(np.diag(theta_tot_red.ravel())) @ Tnew.T @ np.diag(theta_tot_red.ravel()) #revisar
        
        # alpha vector of PH representation of Sojourn time
        soj_alpha = load * (np.diag(theta_tot.ravel()) @ np.kron(np.ones((ma, 1)), np.sum(D1, axis = 1, keepdims=True))).T / lambdaa
        soj_alpha = soj_alpha[nonz[0]]
        
        # alpha vector of PH representation of Waiting time
        wait_alpha = load * (np.diag(theta_tot.ravel()) @ np.linalg.inv(-U) @ np.kron(np.sum(C1, axis = 1, keepdims=True), np.sum(D1, axis = 1, keepdims=True))).T / lambdaa
        wait_alpha=wait_alpha[nonz[0]]
    
    #end
    return  ql ,soj_alpha, wait_alpha, Smat
        