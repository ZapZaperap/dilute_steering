import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import os

no_threads = 14
os.environ["OMP_NUM_THREADS"] = str(no_threads)  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = str(no_threads)  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = str(no_threads)  # export MKL_NUM_THREADS=6
os.environ["NUMEXPR_NUM_THREADS"] = str(no_threads)  # export NUMEXPR_NUM_THREADS=6

import AKLT
import pickle
import time
import numpy as np
import jtools.qutip_tools as qtools
import multiprocessing as mp
import scipy
import gc
import resource
import argparse

parser = argparse.ArgumentParser(description="AKLT excited state calculation")
parser.add_argument("-n", help="The length of the chain", type=int, default=-1)
args = parser.parse_args()
n = args.n

if n == -1:
    n_list = np.arange(3,14)
else:
    n_list = [n]

def my_mp_function(identifier, kwargs):
    kwargs = kwargs.copy()
    estates = kwargs["estates"]
    estates = scipy.linalg.orth(estates.T).T
    eval = kwargs["eval"]

    p_array_2 = np.zeros(shape=(len(estates), len(estates)), dtype=complex)
    p_array_01 = np.zeros(shape=(len(estates), len(estates)), dtype=complex)
    for ix, x in enumerate(estates):
        for iy, y in enumerate(estates):
            rho_12 = (
                AKLT.s012_basis_np.conj().T
                @ qtools.my_ptrace(x, y)
                @ AKLT.s012_basis_np
            )
            # rho_12 = s012_basis_qt.dag() * (x * y.dag()).ptrace((1, 2)) * s012_basis_qt
            # rho_12 = qtools.my_ptrace(x, y)
            # p_array_2[ix, iy] = np.trace(np.array(AKLT.proj_s2) @ rho_12)
            # p_array_01[ix, iy] = np.trace(np.array(AKLT.proj_s01) @ rho_12)

            p_array_2[ix, iy] = sum(rho_12.diagonal()[:5])
            p_array_01[ix, iy] = sum(rho_12.diagonal()[5:])

    p_evals_2, p_evecs_2 = np.linalg.eigh(p_array_2)

    p_evals_01 = sorted(np.linalg.eigvalsh(p_array_01), key=abs)

    out = {
        "p_evals_2": p_evals_2,
        "p_evals_01": p_evals_01,
        "p_array_2": p_array_2,
        "p_array_01": p_array_01,
        "estates": estates,
        "h_eval": eval,
    }

    # In case of paranoia, also return the kwargs
    # out["kwargs"] = kwargs

    # Dumping the result has two functions:
    # 1. A progress report
    # 2. A fallback if the main crashes
    # with open("pickle/run/{identifier}.p".format(identifier=identifier), "wb") as file:
    #    pickle.dump(out, file)

    return (identifier, out)


def my_mp_collector(result):
    global main_dict
    global p_count
    global c_percent

    new_percent = len(main_dict["data"]) / no_data
    if new_percent > c_percent + 0.1 / 100:
        c_percent = new_percent
        ellapsed_time = time.time() - t_start
        left_time = round(ellapsed_time / (c_percent + 0.001) - ellapsed_time)
        logger.info('%s', "n={n} \t Progress: {p_count} / {N} = {x} %  \t ETA: {y} seconds".format(
                x=round(c_percent * 10000) / 100,
                y=left_time,
                p_count=len(main_dict["data"]),
                N=no_data,
                n=n,
            ))

    identifier, out = result

    # write `out` to the global main_dict
    main_dict["data"][identifier] = out
    return


def my_mp_error_cb(e):
    logger.error("AKLT excited-state worker failed", exc_info=e)


####################################################################

for n in n_list:
    gc.collect()
    logger.info('Starting with n = %s', n)
    t_setup_0 = time.time()
    h_aklt = AKLT.h_aklt(n, clebsch_gordan=True)
    logger.info('%s', "n = {n} \t Hamiltonian: done!".format(n=n))
    t_setup_1 = time.time()
    t_diag_0 = t_setup_1
    if True:
        k_evals = min(3 ** n - 2, 15)
        logger.info('n = %s \t starting diagonalizaion for %s / %s evals', n, k_evals, h_aklt.shape[0])
        evals_aklt, estates_aklt = scipy.sparse.linalg.eigsh(
            h_aklt.to("csr").data.as_scipy(), k=k_evals, which="SM"
        )
        estates_aklt = estates_aklt.T
    else:
        evals_aklt, estates_aklt = h_aklt.eigenstates()
        estates_aklt = qtools.qt_to_np(estates_aklt)[:, :, 0]
    t_diag_1 = time.time()

    index_sort = np.argsort(evals_aklt)
    evals_aklt = evals_aklt[index_sort]
    estates_aklt = estates_aklt[index_sort]
    logger.info('%s', "n = {n} \t diagonalization: done!".format(n=n))

    for tol in range(4, 16):
        evals_unique = np.unique(evals_aklt.round(decimals=tol))
        index_partition = [
            np.where(np.abs(evals_aklt - x) < 1 / (10 ** tol))[0] for x in evals_unique
        ]
        degeneracy_list = [len(x) for x in index_partition]
        if sum(degeneracy_list) == len(evals_aklt):
            logger.info('%s %s', "Partitioning sanity check at {tol}: ".format(tol=tol), sum(degeneracy_list) == len(evals_aklt))
            break
    if sum(degeneracy_list) != len(evals_aklt):
        logger.warning('No partitioning found!')

    no_data = len(degeneracy_list)

    kwargs = {}

    main_dict = {
        "n": n,
        "evals": evals_unique,
        "data": {},
        "t_diag": t_diag_1 - t_diag_0,
        "t_setup": t_setup_1 - t_setup_0,
    }

    p_count = 0
    c_percent = 0
    t_start = time.time()

    try:
        pool = mp.Pool(8)

        for e_val, index in zip(evals_unique[1:], index_partition[1:]):
            c_estates = estates_aklt[index]
            c_kwargs = {"estates": c_estates, "eval": e_val}

            pool.apply_async(
                my_mp_function,
                args=(e_val, c_kwargs),
                callback=my_mp_collector,
                error_callback=my_mp_error_cb,
            )

        pool.close()
        pool.join()
        c_max_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        main_dict["max_mem"] = c_max_mem
        main_dict["no_threads"] = no_threads
        logger.info('Mem %s', c_max_mem)

        logger.info('Multiprocessing done!')
        logger.info('Dumping output ...')
        with open(
            "/home/jlangbehn/local_scratch/ising_reservoir/pickle/aklt_excited_states/aklt_excited_states_{n}_test.p".format(
                n=n
            ),
            "wb",
        ) as file:
            pickle.dump(main_dict, file)
        logger.info('Done!')
    except KeyboardInterrupt:
        pool.close()
        pool.terminate()
        pool.join()
