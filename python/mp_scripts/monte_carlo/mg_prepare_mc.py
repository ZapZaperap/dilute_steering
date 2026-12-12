import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import numpy as np
import qutip as qt
import majumdar_ghosh as MG
import jtools.qutip_tools as qtools
import pickle
import argparse
from pathlib import Path
import scipy

parser = argparse.ArgumentParser(description="Prepare data for monte carlo propagation")
parser.add_argument("n", help="The length of the chain", type=int)
parser.add_argument("-postfix", help="Custom name", type=str, default="")
parser.add_argument("--data-root", type=Path, default=Path("/home/jlangbehn/local_scratch/ising_reservoir/pickle"))
args = parser.parse_args()

postfix = args.postfix
if postfix and not postfix.startswith("_"):
    postfix = "_" + postfix
logger.info('Postfix: %s', postfix)

n = args.n
logger.info('Preparing Hamiltonian')
h_mg = MG.h_mg_tot(n, clebsch_gordan=True)
logger.info('Preparing Jump Op')
jump_list = MG.jump_op_dilute(n, c_ops=MG.u_list)
jump_list_15_to_05 = MG.jump_op_dilute(n, c_ops=MG.u_list_15)
logger.info('Preparing MG state')
v1, v2 = MG.mg_ground_state(n)
w1, w2 = scipy.linalg.orth(qtools.qt_to_np([v1, v2])[:, :, 0].T).T
w1, w2 = qt.Qobj(w1, dims=v1.dims), qt.Qobj(w2, dims=v2.dims)
proj_gs = qt.ket2dm(w1) + qt.ket2dm(w2)
logger.info('Preparing Projectors')
#p0_list = qtools.globalize_and_rotate_op(MG.proj_s0, n)
#p1_list = qtools.globalize_and_rotate_op(MG.proj_s1, n)
#p05_list = qtools.globalize_and_rotate_op(MG.proj_s05, n)
#p15_list = qtools.globalize_and_rotate_op(MG.proj_s15, n)

mg_mc_init = {
    "h_mg": h_mg,
    "jump_list": jump_list_15_to_05,
    #"jump_list_15_to_05": jump_list_15_to_05,
    "psi_v1": v1,
    "psi_v2": v2,
    "proj_gs": proj_gs
#    "p0_list": p0_list,
#    "p1_list": p1_list,
#    "p05_list": p05_list,
#    "p15_list": p15_list,
}

logger.info('Trying to open eigenstates')
try:
    with open(
        args.data_root / "mg_excited_states" / f"majumdar_ghosh_excited_states_{n}.p",
        "rb",
    ) as file:
        logger.info('Found eigenstates')
        excited_dict = pickle.load(file)

        evals = excited_dict["evals"]
        p_evals_list = []

        p1_max = (0, 0)
        psi_max = None
        for x in evals[1:]:
            c_data = excited_dict["data"][x]
            p_evals_0 = c_data["p_evals_0"]
            p_evals_1 = c_data["p_evals_1"]
            degeneracy = len(c_data["estates"])
            p_evals_list.append(np.abs(p_evals_1).min())

            if max(p_evals_1) > p1_max[1]:
                p1_max = (x, max(p_evals_1))
                psi_max = c_data["estates"][np.argmax(p_evals_1)]

    mg_mc_init["p2_evals"] = p_evals_list
    mg_mc_init["eigenenergies"] = evals[1:]
    mg_mc_init["psi_max"] = qt.Qobj(psi_max, dims=v1.dims)
    mg_mc_init["p1_min"] = min(p_evals_list)
    mg_mc_init["p1_max"] = p1_max[1]
    mg_mc_init["eigenenergie_p1_max"] = p1_max[0]
except FileNotFoundError:
    mg_mc_init["psi_max"] = qt.rand_ket(v1.dims[0])
    logger.warning("Majumdar–Ghosh excited-state input is missing")


output = args.data_root / "mg_propagation" / "monte_carlo" / f"mg_mc_init_{n}{postfix}.p"
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("wb") as file:
    pickle.dump(mg_mc_init, file)
logger.info("Wrote Majumdar–Ghosh initialization to %s", output)
