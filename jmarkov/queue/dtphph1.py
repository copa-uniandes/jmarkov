
import numpy as np 

def dtphph1(alpha, T, beta, S, maxnumcomp = 1000, verbose = 0, nargout = 2):

    #Defalut settimgs
    #maxnumcomp = 1000
    #verbose = 0

    #arrivals
    ma = alpha.shape[1]
    t = np.ones((ma, 1)) - T @ np.ones((ma, 1))
    avga = (alpha @ np.linalg.inv(np.eye(ma) - T) @ np.ones((ma, 1)))

    #Service
    ms = beta.shape[1]
    s = np.ones((ms, 1)) - S @ np.ones((ms, 1))
    avgs = beta @ np.linalg.inv(np.eye(ms) - S) @ np.ones((ms, 1))

    mtot = ma * ms
    rho = avgs / avga

    if rho >= 1:
        print(f"ERROR: qdtphph1: Load exceeds one. The load of the system {rho} exceeds one")
        ql, wait_alpha, wait_T = None, None, None
        return ql, wait_alpha, wait_T

    # Compute classic QBD blocks B0, B1, A0, A1 and A2
    A0 = np.kron(t @ alpha, S)
    A1 = np.kron(T, S) + np.kron(t @ alpha, s @ beta)
    B0 = np.kron(t @ alpha, np.eye(ms))
    #A2 = np.kron(T, s @ beta)
    #B1 = np.kron(T, np.eye(ms))

    #Compute QBD blocks in approach Latouche & Ramaswami
    A0pp = np.kron(alpha, np.eye(ms)) @ np.linalg.inv(np.eye(mtot) - np.kron(T, S)) @ np.kron(t, S)
    A0mp = np.kron(np.eye(ma), beta) @ np.linalg.inv(np.eye(mtot) - np.kron(T, S)) @ np.kron(t, S)
    A2pm = np.kron(alpha, np.eye(ms)) @ np.linalg.inv(np.eye(mtot) - np.kron(T, S)) @ np.kron(T, s)
    #A2mm = np.kron(np.eye(ma), beta) @ np.linalg.inv(np.eye(mtot) - np.kron(T, S)) @ np.kron(T, S)
    A2mm = np.kron(np.eye(ma), beta) @ np.linalg.inv(np.eye(mtot) - np.kron(T, S)) @ np.kron(T, s)
    A1pp = np.kron(alpha, np.eye(ms)) @ np.linalg.inv(np.eye(mtot) - np.kron(T, S)) @ np.kron(t, s @ beta )
    A1mp = np.kron(np.eye(ma), beta) @ np.linalg.inv(np.eye(mtot) - np.kron(T, S)) @ np.kron(t, s @ beta)

    A0n = np.block([[A0pp, np.zeros((ms, ma))], [A0mp, np.zeros((ma, ma))]])
    A2n = np.block([[np.zeros((ms, ms)), A2pm], [np.zeros((ma, ms)), A2mm]])
    A1n = np.block([[A1pp, np.zeros((ms, ma))], [A1mp, np.zeros((ma, ma))]])

    #Compute Gamma

    itB0 = np.linalg.inv(np.eye(ma + ms) - A1n) @ A0n
    itB2 = np.linalg.inv(np.eye(ma + ms) - A1n) @ A2n
    gamma = itB2[:ms, ms:]
    itT = itB0
    check = 1
    numit = 1
    while np.linalg.norm(np.ones((ms, 1)) - gamma @ np.ones((ma, 1))) > 1e-10:
        itA1 = itB0 @ itB2 + itB2 @ itB0
        itB0 = np.linalg.inv(np.eye(ma + ms) - itA1) @ np.linalg.matrix_power(itB0, 2)
        itB2 = np.linalg.inv(np.eye(ma + ms) - itA1) @ np.linalg.matrix_power(itB2, 2)
        tmp = itT @ itB2
        gamma = gamma + tmp[:ms, ms:]
        itT = itT @ itB0
    #end while

    Gm = np.linalg.inv(np.eye(ma) - A0mp @ gamma) @ A2mm + np.linalg.inv(np.eye(ma) - A0mp @ gamma) @ A1mp @ gamma

    #Compute queue length distribution
    Gstar = np.linalg.inv(np.eye(mtot) - A1) @ (np.kron(T, s @ beta) + np.kron(t, S) @ gamma @ Gm @ np.kron(np.eye(ma), beta))
    Rstar = A0 @ np.linalg.inv(np.eye(mtot) - A1 - A0 @ Gstar)
    Rstar0 = B0 @ np.linalg.inv(np.eye(mtot) - A1 - A0 @ Gstar)

    #Compute pi_0
    stv = np.kron((1 - rho) * np.linalg.inv(beta @ gamma @ np.linalg.inv(np.eye(ma) - T) @ np.ones((ma, 1))) @ beta @ gamma @ np.linalg.inv(np.eye(ma) - T), beta)

    #Compute pi_1
    stv = np.vstack((stv, stv @ Rstar0))

    #Compiute pi_2, ...
    sumpi = np.sum(np.sum(stv))
    numit = 1
    while (sumpi < (1 - 1e-10)) and numit < maxnumcomp: #1+numit
        stv= np.vstack((stv, (stv[numit, :] @ Rstar).reshape(1, mtot)))
        numit += 1
        sumpi = sumpi + np.sum(stv[numit, :])
        if verbose > 0:
            module = numit % verbose
            if module == 0:
                print(f"Accumulated mass after {numit} iterations: {sumpi}")
    
    #end while
    ql = np.sum(stv, axis = 1, keepdims=True).T
    stv = np.reshape(stv.T, (1, -1), order = 'F')

    if numit == maxnumcomp: #1 + maxnumcomp
        print(f"Maximum Number of Components {numit} reached") #{numit - 1}

    #Compute Waiting & Sojourn time distribution
    if nargout > 1:
        #1. (number in queue, service phase) after arrival
        stva = np.reshape(stv, (mtot, stv.shape[1] // mtot), order = 'F').T
        stva_1 = stva[1:, :] @ np.kron(t, s @ beta)

        stva_2 = stva[0:1, :] @ np.kron(t, np.eye(ms))

        stva_3 = stva[1:-1, :] @ np.kron(t, S)

        stva = stva_1 + np.vstack((stva_2, stva_3))

        #
        stva = stva / np.sum(np.sum(stva))
        length = stva.shape[0]
        stva = np.reshape(stva.T, (1, length * ms), order = 'F')

        #2. Some memory preallocation
        wait = np.zeros((1, length * 2 * int(np.ceil(1/avgs))))
        soj = np.zeros((1, length * 2 * int(np.ceil(1/avgs))))

        temp = np.zeros((ms * length, 1))
        temp[:ms, :] = s 
        wait[0, 0] = np.sum(stva[0, : ms]) #waiting time = 0
        soj[0, 0] = 0
        i = 1
        j = 1

        while min(np.sum(wait), np.sum(soj)) < 1-1e-10:
            wait[0, j] = (stva[0, ms : (i + 1) * ms] @ temp[: i * ms, 0])
            soj[0, j] = (stva[0, : i * ms] @ temp[: i * ms, 0])
            temp = np.reshape(temp, (ms, length), order = 'F')
            temp[:, : i + 1] = (S @ np.hstack((temp[:, :i], np.zeros((ms, 1)))) + s @ beta @ np.hstack((np.zeros((ms, 1)), temp[:, :i])))
            temp = np.reshape(temp, (ms * length, 1), order = 'F')
            i = min(i + 1, length - 1)
            j += 1
        #end while

        #Statistics
        wait = wait[:, : (np.where(wait[0, :] > 10** (-10))[0]).max() + 1] if (np.where(wait[0, :] > 10** (-10))[0]).size > 0 else wait[:, : 0]
        soj = soj[:, : (np.where(soj[0, :] > 10** (-10))[0]).max() + 1] if (np.where(soj[0, :] > 10** (-10))[0]).size > 0 else soj[:, : 0]
        #If not return an empty matrix
    return ql, wait, soj
                

