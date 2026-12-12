import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import os

os.environ["OMP_NUM_THREADS"] = "1"  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = "1"  # export MKL_NUM_THREADS=6
os.environ["NUMEXPR_NUM_THREADS"] = "1"  # export NUMEXPR_NUM_THREADS=6

import scipy.sparse.linalg

import AKLT
import pickle
import itertools
import time
import multiprocessing as mp
import jtools.qutip_tools as qtools
import numpy as np
import qutip as qt

n = 4
qtools.generate_paulis(n)

h_aklt = AKLT.h_aklt(n)
jump_list = AKLT.jump_op_dilute(n)

evals_aklt, estates_aklt = h_aklt.eigenstates()

s2_coupler_list = qtools.globalize_and_rotate_op(AKLT.s2_coupler, n)
s2_x_list = qtools.globalize_and_rotate_op(AKLT.s2_x)

# h_coh_int = s2_x_list[0] + s2_x_list[1]
h_coh_int = s2_coupler_list[0] + s2_coupler_list[1]


ψ_aklt = estates_aklt[0]
ρ_aklt = ψ_aklt * ψ_aklt.dag()
ψ_aklt_np = np.array(ψ_aklt)[:, 0]
ρ_aklt_np = np.array(ρ_aklt)
ρ_aklt_flat = ρ_aklt_np.flatten()


def my_mp_function(x):
    identifier, kwargs = x
    alpha = kwargs["alpha"]
    gamma = kwargs["gamma"]
    if alpha == 0.0 or gamma == 0.0:
        out = {
            "e_vals_v_0": np.zeros(50, dtype=complex),
            "e_vals_v_rand": np.zeros(50, dtype=complex),
        }
        return (identifier, out)

    ham = h_aklt + alpha * h_coh_int  # + alpha * h_coh_int
    c_ops = [np.sqrt(gamma) * x for x in jump_list]
    liouvillian = qt.superoperator.liouvillian(H=ham, c_ops=c_ops)

    try:
        evals_v_rand, _ = scipy.sparse.linalg.eigs(
            liouvillian.data, k=50, which="LM", tol=0, sigma=-1e-15
        )

    except Exception as e:
        logger.warning("Eigensolver failed for %s: %s", x, e)

    out = {"e_vals_v_rand": evals_v_rand}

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
    logger.error("Alpha-gamma worker failed: %s", x)


####################################################################

n_points = 100
alpha_list = np.linspace(0, 1, 100)
gamma_list = np.linspace(0, 1, 100)

# alpha_list = np.linspace(0, 10, 100)
# gamma_list = np.linspace(0, 10, 100)

var_param_list = [alpha_list, gamma_list]
var_param_names = ["alpha", "gamma"]
no_data = np.prod([len(x) for x in var_param_list])

kwargs = {}

main_dict = {
    "var_param_list": var_param_list,
    "var_param_names": var_param_names,
    "kwargs": kwargs,
    # "coherent_interaction": h_coh_int,
    "data": {},
}

c_percent = 0
t_start = time.time()

try:
    pool = mp.Pool(8)
    a_list = []
    job_list = []
    for i, c_vars in enumerate(itertools.product(*var_param_list)):
        c_kwargs = kwargs.copy()
        for var, var_name in zip(c_vars, var_param_names):
            c_kwargs[var_name] = var
        job_list.append((c_vars, c_kwargs))
        # a_result = pool.apply_async(my_mp_function,
        #                 args=(c_vars, c_kwargs),
        #                 callback=my_mp_collector,
        #                 error_callback=my_mp_error_cb)
    results = []
    # job_list = job_list[50*100+120:]
    logger.info("Starting sweep with %d jobs", len(job_list))
    for x in pool.imap_unordered(my_mp_function, job_list):
        results.append(x)

    pool.close()
    pool.join()

    for x in results:
        identifier, out = x
        main_dict["data"][identifier] = out
    logger.info('Multiprocessing done!')
    with open(
        "/local_scratch/jlangbehn/ising_reservoir/pickle/n4_alpha_gamma_s2x_no_zoom.p",
        "wb",
    ) as file:
        pickle.dump(main_dict, file)
    logger.info('Dumping output ...')
    logger.info('Done!')
except KeyboardInterrupt:
    pool.close()
    pool.terminate()
    pool.join()
