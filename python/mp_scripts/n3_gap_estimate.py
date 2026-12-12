import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import os

os.environ["OMP_NUM_THREADS"] = "1"  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = "1"  # export MKL_NUM_THREADS=6
os.environ["NUMEXPR_NUM_THREADS"] = "1"  # export NUMEXPR_NUM_THREADS=6

import AKLT
import pickle
import itertools
import time
import multiprocessing as mp
import jtools.qutip_tools as qtools
import qutip as qt
import numpy as np

n = 3
qtools.generate_paulis(n)

h_aklt = AKLT.h_aklt(n)
jump_list = AKLT.jump_op_dilute(n)

evals_aklt, estates_aklt = h_aklt.eigenstates()


def my_mp_function(identifier, kwargs):
    kwargs = kwargs.copy()
    alpha = kwargs["alpha"]
    gamma = kwargs["gamma"]
    ham = alpha * h_aklt
    c_ops = [np.sqrt(gamma) * x for x in jump_list]
    liouvillian = qt.superoperator.liouvillian(H=ham, c_ops=c_ops)

    e_vals = liouvillian.eigenenergies()
    sorted_indices = np.argsort(np.abs(e_vals.real))
    e_vals = e_vals[sorted_indices]

    out = {
        "e_vals": e_vals,
        # "e_states": e_states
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
    logger.error("Gap-estimate worker failed: %s", x)


####################################################################

n_points = 100
alpha_list = np.linspace(0, 1, 100)
gamma_list = np.linspace(0, 1, 100)

var_param_list = [alpha_list, gamma_list]
var_param_names = ["alpha", "gamma"]
no_data = np.prod([len(x) for x in var_param_list])

kwargs = {}

main_dict = {
    "var_param_list": var_param_list,
    "var_param_names": var_param_names,
    "kwargs": kwargs,
    "data": {},
}

c_percent = 0
t_start = time.time()

try:
    pool = mp.Pool(8)

    for i, c_vars in enumerate(itertools.product(*var_param_list)):
        c_kwargs = kwargs.copy()
        for var, var_name in zip(c_vars, var_param_names):
            c_kwargs[var_name] = var

        pool.apply_async(
            my_mp_function,
            args=(c_vars, c_kwargs),
            callback=my_mp_collector,
            error_callback=my_mp_error_cb,
        )

    pool.close()
    pool.join()

    logger.info('Multiprocessing done!')
    logger.info('Dumping output ...')
    with open(
        "/local_scratch/jlangbehn/ising_reservoir/pickle/n3_gap_estimate.p", "wb"
    ) as file:
        pickle.dump(main_dict, file)
    logger.info('Done!')
except KeyboardInterrupt:
    pool.close()
    pool.terminate()
    pool.join()
