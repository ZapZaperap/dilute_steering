import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import os

# os.environ["OMP_NUM_THREADS"] = "16"  # export OMP_NUM_THREADS=4
# os.environ["OPENBLAS_NUM_THREADS"] = "16"  # export OPENBLAS_NUM_THREADS=4
# os.environ["MKL_NUM_THREADS"] = "16"  # export MKL_NUM_THREADS=6
# os.environ["NUMEXPR_NUM_THREADS"] = "16"  # export NUMEXPR_NUM_THREADS=6

import majumdar_ghosh as MG
import pickle
import time
import multiprocessing as mp
import jtools.qutip_tools as qtools
import numpy as np
import gc
import scipy


def my_mp_function(identifier, kwargs):
    kwargs = kwargs.copy()
    estates = kwargs["estates"]
    estates = scipy.linalg.orth(estates.T).T
    eval = kwargs["eval"]

    p_array_0 = np.zeros(shape=(len(estates), len(estates)), dtype=complex)
    p_array_1 = np.zeros(shape=(len(estates), len(estates)), dtype=complex)
    p_array_05 = np.zeros(shape=(len(estates), len(estates)), dtype=complex)
    p_array_15 = np.zeros(shape=(len(estates), len(estates)), dtype=complex)

    for ix, x in enumerate(estates):
        for iy, y in enumerate(estates):
            rho_12 = (
                MG.s01_basis_np.conj().T
                @ qtools.my_ptrace(x, y, h_dim=4)
                @ MG.s01_basis_np
            )
            rho_123 = (
                MG.s0515_basis_np.conj().T
                @ qtools.my_ptrace(x, y, h_dim=8)
                @ MG.s0515_basis_np
            )

            p_array_0[ix, iy] = (x.conj().T @ proj_0 @ y)
            p_array_1[ix, iy] = (x.conj().T @ proj_1 @ y)

            p_array_05[ix, iy] = (x.conj().T @ proj_05 @ y)
            p_array_15[ix, iy] = (x.conj().T @ proj_15 @ y)

    p_evals_0 = sorted(np.linalg.eigvalsh(p_array_0), key=abs)
    p_evals_1 = sorted(np.linalg.eigvalsh(p_array_1), key=abs)

    p_evals_05 = sorted(np.linalg.eigvalsh(p_array_05), key=abs)
    p_evals_15 = sorted(np.linalg.eigvalsh(p_array_15), key=abs)

    out = {
        "p_evals_0": p_evals_0,
        "p_evals_1": p_evals_1,
        "p_array_0": p_array_0,
        "p_array_1": p_array_1,
        "p_evals_05": p_evals_05,
        "p_evals_15": p_evals_15,
        "p_array_05": p_array_05,
        "p_array_15": p_array_15,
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


def my_mp_error_cb(x):
    logger.error("Excited-state worker failed: %s", x)


####################################################################

for n in np.arange(4, 24, 2):
    gc.collect()
    logger.info('Starting with n = %s', n)
    # qtools.generate_paulis(n)
    t_setup_0 = time.time()
    h_mg_tot = MG.h_mg_tot(n, clebsch_gordan=True)
    logger.info('%s', "n = {n} \t Hamiltonian: done!".format(n=n))
    proj_0 = np.array(qtools.globalize_operator(MG.proj_s0, n))
    proj_1 = np.array(qtools.globalize_operator(MG.proj_s1, n))
    proj_05 = np.array(qtools.globalize_operator(MG.proj_s05, n))
    proj_15 = np.array(qtools.globalize_operator(MG.proj_s15, n))
    t_setup_1 = time.time()
    t_diag_0 = t_setup_1
    if True:
        k_evals = min(2 ** n - 2, 200)
        logger.info('n = %s \t starting diagonalizaion for %s / %s evals', n, k_evals, h_mg_tot.shape[0])
        evals_mg, estates_mg = scipy.sparse.linalg.eigsh(
            h_mg_tot.data, k=k_evals, which="SM"
        )
        estates_mg = estates_mg.T
    else:
        evals_mg, estates_mg = h_mg.eigenstates()
        estates_mg = np.array(estates_mg)[:, :, 0]
    t_diag_1 = time.time()

    index_sort = np.argsort(evals_mg)
    evals_mg = evals_mg[index_sort]
    estates_mg = estates_mg[index_sort]
    logger.info('%s', "n = {n} \t diagonalization: done!".format(n=n))

    for tol in range(4, 16):
        evals_unique = np.unique(evals_mg.round(decimals=tol))
        index_partition = [
            np.where(np.abs(evals_mg - x) < 1 / (10 ** tol))[0] for x in evals_unique
        ]
        degeneracy_list = [len(x) for x in index_partition]
        if sum(degeneracy_list) == len(evals_mg):
            logger.info('%s %s', "Partitioning sanity check at {tol}: ".format(tol=tol), sum(degeneracy_list) == len(evals_mg))
            break
    if sum(degeneracy_list) != len(evals_mg):
        logger.warning('No partitioning found!')

    no_data = len(degeneracy_list)

    kwargs = {}

    main_dict = {
        "n": n,
        "evals": evals_unique,
        "data": {},
        "t_setup": t_setup_1 - t_setup_0,
        "t_diag": t_diag_1 - t_diag_0,
    }

    c_percent = 0
    t_start = time.time()

    try:
        pool = mp.Pool(8)

        for e_val, index in zip(evals_unique, index_partition):
            c_estates = estates_mg[index]
            c_kwargs = {"estates": c_estates, "eval": e_val}

            pool.apply_async(
                my_mp_function,
                args=(e_val, c_kwargs),
                callback=my_mp_collector,
                error_callback=my_mp_error_cb,
            )

        pool.close()
        pool.join()

        logger.info('Multiprocessing done!')
        logger.info('Dumping output ...')
        with open(
            f"/home/jlangbehn/local_scratch/ising_reservoir/pickle/mg_excited_states/majumdar_ghosh_excited_states_{n}_sanity.p",
            "wb",
        ) as file:
            pickle.dump(main_dict, file)
        logger.info('Done!')
    except KeyboardInterrupt:
        pool.close()
        pool.terminate()
        pool.join()
