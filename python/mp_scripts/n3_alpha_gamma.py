import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import os

os.environ["OMP_NUM_THREADS"] = "1"  # export OMP_NUM_THREADS=4
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # export OPENBLAS_NUM_THREADS=4
os.environ["MKL_NUM_THREADS"] = "1"  # export MKL_NUM_THREADS=6
os.environ["NUMEXPR_NUM_THREADS"] = "1"  # export NUMEXPR_NUM_THREADS=6

import pickle
import itertools
import time
import multiprocessing as mp
import AKLT
import jtools.qutip_tools as qtools
import qutip as qt
import numpy as np

n = 3
qtools.generate_paulis(n)

h_aklt = AKLT.h_aklt(n)
jump_list = AKLT.jump_op_dilute(n)

s2_coupler_list = qtools.globalize_and_rotate_op(AKLT.s2_coupler, n)
s2_x_list = qtools.globalize_and_rotate_op(AKLT.s2_x, n)
j2_x_list = qtools.globalize_and_rotate_op(AKLT.j2_x, n)

#h_coh_int = s2_x_list[0] + s2_x_list[1]
#h_coh_int = s2_coupler_list[0] + s2_coupler_list[1]
h_coh_int = j2_x_list[0] + j2_x_list[1]

evals_aklt, estates_aklt = h_aklt.eigenstates()

ψ_aklt = estates_aklt[0]


def my_mp_function(identifier, kwargs):
    kwargs = kwargs.copy()
    alpha = kwargs["alpha"]
    gamma = kwargs["gamma"]
    ham = h_aklt + alpha * h_coh_int
    c_ops = [np.sqrt(gamma) * x for x in jump_list]
    liouvillian = qt.superoperator.liouvillian(H=ham, c_ops=c_ops)
    e_vals = liouvillian.eigenenergies()
    e_vals = np.array(sorted(e_vals, key=lambda x: np.abs(np.real(x))))

    out = {"e_vals": e_vals}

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
# alpha_list = np.linspace(0, 1, 100)
# gamma_list = np.linspace(0, 1, 100)

alpha_list = np.linspace(0, 1, 100)
gamma_list = np.linspace(0, 0.1, 100)

var_param_list = [alpha_list, gamma_list]
var_param_names = ["alpha", "gamma"]
no_data = np.prod([len(x) for x in var_param_list])

kwargs = {}

main_dict = {
    "var_param_list": var_param_list,
    "var_param_names": var_param_names,
    "kwargs": kwargs,
    "coherent_interaction": h_coh_int,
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
        "/local_scratch/jlangbehn/ising_reservoir/pickle/aklt_add_coherent/n3_alpha_gamma_j2x_half_zoom.p",
        "wb",
    ) as file:
        pickle.dump(main_dict, file)
    logger.info('Done!')
except KeyboardInterrupt:
    pool.close()
    pool.terminate()
    pool.join()
