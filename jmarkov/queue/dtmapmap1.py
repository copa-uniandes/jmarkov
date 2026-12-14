
import numpy as np

from jmarkov.qbd.fstat import stat
from jmarkov.qbd.fi import fi
from jmarkov.qbd.pi import pi
from jmarkov.qbd.lr import lr
from jmarkov.qbd.iss import iss
from jmarkov.qbd.ni import ni
from jmarkov.qbd.cr import cr

def dtmapmap1(C0, C1, D0, D1, nargout = 2, qbd = 'CR', shift = True, technique = 'Shift', maxnumcomp = 1000, verbose = 0, rapcomp = 0):

    #the nargout of the qbd is 2 if the nargout of the queue is 1 
    #the nargout of the qbd is 3 if the nargout of the queue is 2 
    
    if nargout == 1:
        nargout_qbd = 2
    elif nargout == 2:
        nargout_qbd = 3
    
    # arrivals
    ma=C0.shape[0]
    C = C0+C1
    avga = stat(C) @ C1 @ np.ones((ma,1))
    
    # service
    ms = D0.shape[0]
    D = D0 + D1
    pi_D = stat(D)
    avgs = pi_D @ D1 @ np.ones((ms,1))
    
    mtot = ms * ma
    rho = avga / avgs
    
    if rho > 1:
        print(f"ERROR: Python :qdtmapmap1: Load Exceeds One. The load of the system {rho} exceeds one")
        ql ,soj, wait = None, None, None
        return ql, soj, wait
    
    #Compute classic QBD blocks A0, A1 and A2
    Am1 = np.kron(C0, D1)
    A0 = np.kron(C0, D0) + np.kron(C1, D1)
    A1 = np.kron(C1, D0)
    Bm1 = np.kron(C0, D1)
    B0 = np.kron(C0, np.eye(ms))
    B1 = np.kron(C1, np.eye(ms))
    
    if qbd == 'FI':
        #QBD_FI(A0, A1, A2, nargout, shift, technique, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #shift can be True or False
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
        G, R, U   = iss(Am1, A0, A1, nargout_qbd, technique, maxnumcomp, verbose, rapcomp)
    elif qbd == 'NI':
        #QBD_NI(A0, A1, A2, nargout, technique, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #technique: ['Sylvest', 'Estimat', 'U-DirectSum']
        G, R, U = ni(Am1, A0, A1, nargout_qbd, technique, maxnumcomp, verbose, rapcomp)
    else:
        #QBD_CR(A0, A1, A2, nargout, technique, MaxNumIt, Verbose, RAPComp):
        #nargout: {1, 2, 3}
        #technique: 'Basic', 'Shift'
        G, R, U =cr(Am1, A0, A1, nargout_qbd, technique, maxnumcomp, verbose, rapcomp)
    
    stv = pi(Bm1, B0, R, np.vstack((B1, A0 + R @ Am1)), maxnumcomp, verbose, 0) 
    
    #Compute queue length distribution
    ql = np.zeros((1, stv.shape[1] // mtot))
    for i in range(ql.shape[1]):
        ql[0, i] = np.sum(stv[0, i * mtot:(i + 1) * mtot])

    #Default values for waiting and sojourn time distributions
    wait = np.empty((1, 0))
    soj = np.empty((1, 0))
    
    #Compute Waiting & Sojourn time distribution
    if nargout > 1:
        #1. (number in queue, service phase) after arrival
        stva = np.reshape(stv, (mtot, stv.shape[1] // mtot), order='F').T
        
        K1 = np.kron(np.sum(C1, axis=1, keepdims=True), D1)
        K0 = np.kron(np.sum(C1, axis=1, keepdims=True), D0)
        Ke = np.kron(np.sum(C1, axis=1, keepdims=True), np.eye(ms))
        stva = (stva[1:, :] @ K1 + np.vstack((stva[0:1, :] @ Ke, stva[1:-1, :] @ K0)))
        
        stva = stva / (np.sum(stva))
        lenght = stva.shape[0]
        stva = np.reshape(stva.T, (1, lenght * ms), order='F')
        
        #2. some memory preallocation
        wait = np.zeros((1, (lenght * 2 * int(np.ceil(1/avgs)))))
        soj = np.zeros((1, (lenght * 2 * int(np.ceil(1/avgs)))))
        
        temp = np.zeros(((ms * lenght), 1))
        temp[:ms, :] = np.sum(D1, axis=1, keepdims=True) 
        wait[0, 0] = np.sum(stva[0, :ms]) #waiting time = 0
        soj[0, 0] = 0
        i = 1 
        j = 1 
        
        while min(np.sum(wait), np.sum(soj)) < 1-10 ** (-10):
            wait[0, j] = stva[0, ms:(1 + i) * ms] @ temp[: i * ms, 0]
            soj[0, j] = stva[0, : i * ms] @ temp[: i * ms, 0]
            temp = np.reshape(temp, (ms, lenght), order='F')
            temp[:, :i + 1] = (D0 @ np.hstack((temp[:, : i], np.zeros((ms, 1)))) + D1 @ np.hstack((np.zeros((ms, 1)), temp[:, : i])))
            temp = np.reshape(temp, (ms * lenght, 1), order='F')
            i = min(i + 1, lenght - 1)
            j += 1
        wait = wait.ravel()[ : np.max(np.where(wait.ravel() > 10 ** (-10))[0]) + 1].reshape(1, -1) if (np.where(wait.ravel() > 10 ** (-10))[0]).size else (np.empty((1, 0)))
        soj = soj.ravel()[ : np.max(np.where(soj.ravel() > 10 ** (-10))[0]) + 1].reshape(1, -1) if (np.where(soj.ravel() > 10 ** (-10))[0]).size else np.empty((1, 0))
    
    #end
    return  ql ,soj, wait


    

    
        
                               
                               
    