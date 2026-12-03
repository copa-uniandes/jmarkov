

import numpy as np 

def ctphph1(alpha, T, beta, S, maxnumcomp = 1000, verbose = 0, nargout = 2):

    #if maxnumcomp == "":
    #        maxnumcomp = 1000
    #if verbose == "":
    #        verbose = 0

    #arrivals
    ma=alpha.shape[1]
    t = -T @ np.ones((ma,1))
    avgt = (alpha @ np.linalg.inv(-T) @ np.ones((ma,1)))#[0,0]

    #service 
    ms=beta.shape[1]
    s = -S @ np.ones((ms,1))
    avgs = (beta @ np.linalg.inv(-S) @ np.ones((ms,1)))#[0,0]

    mtot = ms * ma
    rho = avgs / avgt
    if rho >= 1:
           print(f"qctphph1: Load Exceeds One. The load {rho} of the system exceeds one")
           ql, wait_alpha, wait_T = None, None, None
           return ql, wait_alpha, wait_T

    #Compute classic QBD blocks A0, A1 and A2
    A0 = np.kron(t @ alpha, np.eye(ms))
    A1 = np.kron(T, np.eye(ms)) + np.kron(np.eye(ma), S)
    #A2 = np.kron(np.eye(ma), s @ beta)
    #B = np.kron(T, np.eye(s))

    #Compute QBD blocks in approach Latouche & Ramaswami
    invmA1 = np.linalg.inv(-A1)
    A0pp = np.kron(alpha, np.eye(ms)) @ invmA1 @ np.kron(t, np.eye(ms))
    A0mp = np.kron(np.eye(ma), beta) @ invmA1 @ np.kron(t, np.eye(ms))
    A2pm = np.kron(alpha, np.eye(ms)) @ invmA1 @ np.kron(np.eye(ma), s)
    A2mm = np.kron(np.eye(ma), beta) @ invmA1 @ np.kron(np.eye(ma), s)

    A0n = np.block([[A0pp, np.zeros((ms, ma))], [A0mp, np.zeros((ma, ma))]])
    A2n = np.block([[np.zeros((ms, ms)), A2pm], [np.zeros((ma, ms)), A2mm]])

    #Compute matrix Gamma: NE corner of matrix G
    itB0 = A0n
    itB2 = A2n.copy()
    gamma = itB2[:ms, ms:]
    itT = itB0.copy()
    check = 1
    numit = 1
    while check > 10**(-14):
           itA1 = itB0 @ itB2 + itB2 @ itB0
           itB0 = np.linalg.inv(np.eye(ma + ms) - itA1) @ np.linalg.matrix_power(itB0, 2)
           itB2 = np.linalg.inv(np.eye(ma + ms) - itA1) @ np.linalg.matrix_power(itB2, 2)
           tmp = itT@itB2
           gamma = gamma + tmp[:ms, ms:]
           itT = itT @itB0
           check = np.linalg.norm(np.ones((ms, 1)) - gamma @ np.ones((ma, 1)))
           numit += 1
           if verbose == 1:
               print(f"Check after Iteration {numit}, check = {check}")

    #end while
    Gm = np.linalg.inv(np.eye(ma) - A0mp @ gamma) @ A2mm
    R_Gam = A0pp @ np.linalg.inv(np.eye(ms) - gamma @ A0mp)

    #c
    Gstar = invmA1 @ np.kron(np.eye(ma), s @ beta) + invmA1 @ np.kron(t, np.eye(ms)) @ gamma @ Gm @ np.kron(np.eye(ma), beta)
    Rstar = A0 @ np.linalg.inv(-A1 - A0 @ Gstar)

    #Compute pi_0
    pi = np.kron((1-rho) @ np.linalg.inv(beta @ gamma @ np.linalg.inv(-T) @ np.ones((ma,1))) @ beta @ gamma @ np.linalg.inv(-T), beta)

    #Compute pi_1, ...
    sumpi = np.sum(pi)
    numit = 1
    while (sumpi < 1 - 10**(-10)) and (numit < 1 + maxnumcomp):
           #pi[numit, :mtot] = pi[numit, :] @ Rstar #compute pi_(numit+1)
           pi = np.vstack((pi, (pi[numit - 1, :] @ Rstar).reshape(1, mtot)))
           numit += 1
           sumpi = sumpi + np.sum(pi[numit - 1, :])
           if verbose > 0:
                  module = numit % verbose
                  if module == 0:
                        print(f"Accumulated mass after {numit} iterations: {sumpi}")
    #end while

    ql = np.sum(pi, axis = 1, keepdims = True).T
    pi = pi.reshape((1, -1), order = 'C')
    if (numit == 1 + maxnumcomp):
          print(f"WARNING: Maximum number of Components {numit-1} reached")

    #Compute waiting time PH representation
    if nargout > 1:
          sigtilde = np.linalg.inv(beta @ np.linalg.inv(S) @ np.ones((ms, 1))) @ beta @ np.linalg.inv(S)
          Delta = np.diag(sigtilde.ravel())
          wait_T = np.linalg.inv(Delta) @ (S + R_Gam @ s @ beta).T @ Delta
          sigrho = rho @ sigtilde
          theta = (-beta @ np.linalg.inv(S) @ np.ones((ms, 1))) *(s.T @ Delta)
          D = np.linalg.inv(Delta) @ R_Gam.T @ Delta
          #wait_alpha = (1 - np.linalg.inv(beta @ np.linalg.inv(np.eye(ms) - R_Gam) @ np.ones((ms, 1))) @ beta @ np.ones((ms, 1))) @ np.linalg.inv(theta @ D @ np.ones((ms, 1)))
          wait_alpha = ((1 - 1 / (beta @ np.linalg.inv(np.eye(ms) - R_Gam) @ np.ones((ms, 1)))) * (beta @ np.ones((ms, 1))) * (1 / (theta @ D @ np.ones((ms, 1)))) * (theta @ D))
    #end

    return ql, wait_alpha, wait_T
        

          
