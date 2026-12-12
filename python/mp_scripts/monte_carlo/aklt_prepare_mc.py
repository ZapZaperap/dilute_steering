import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import numpy as np
import AKLT
import pickle
import argparse
from pathlib import Path

import qutip as qt
from jtools import qutip_tools as qtools

parser = argparse.ArgumentParser(description="Prepare data for monte carlo propagation")
parser.add_argument("n", help="The length of the chain", type=int)
parser.add_argument("-postfix", help="Postfix name", type=str, default="")
parser.add_argument("--data-root", type=Path, default=Path("/local_scratch/jlangbehn/ising_reservoir/pickle"))
args = parser.parse_args()

n = args.n
postfix = args.postfix
if postfix and not postfix.startswith("_"):
    postfix = "_" + postfix

logger.info('Preparing Hamiltonian')
h_aklt = AKLT.h_aklt(n)
logger.info('Preparing additional coherent interactions')
s2_x_list = qtools.globalize_and_rotate_op(AKLT.s2_x, n)
h_aklt += sum(s2_x_list[:-1])
logger.info('Preparing Jump Op')
jump_list = AKLT.jump_op_dilute(n)
logger.info('Preparing Projector')
proj_s2_global = AKLT.proj_s2_global(n)
logger.info('Preparing AKLT state')
psi_aklt = AKLT.mps_aklt(n)
logger.info('Preparing Projectors')
p0_list = qtools.globalize_and_rotate_op(AKLT.proj_s0, n)
p1_list = qtools.globalize_and_rotate_op(AKLT.proj_s1, n)
p2_list = qtools.globalize_and_rotate_op(AKLT.proj_s2, n)

aklt_mc_init = {
    "h_aklt": h_aklt,
    "jump_list": jump_list,
    "psi_aklt": psi_aklt,
    "p0_list": p0_list,
    "p1_list": p1_list,
    "p2_list": p2_list,
}

logger.info('Trying to open eigenstates')
try:
    with open(
        args.data_root / "aklt_excited_states" / f"aklt_excited_states_{n}.p",
        "rb",
    ) as file:
        logger.info('Found eigenstates')
        excited_dict = pickle.load(file)

        evals = excited_dict["evals"]
        p_evals_list = []

        p2_max = (0, 0)
        psi_max = None
        for x in evals[1:]:
            c_data = excited_dict["data"][x]
            p_evals_2 = c_data["p_evals_2"]
            p_evals_01 = c_data["p_evals_01"]
            degeneracy = len(c_data["estates"])
            p_evals_list.append(np.abs(p_evals_2).min())

            if max(p_evals_2) > p2_max[1]:
                p2_max = (x, max(p_evals_2))
                psi_max = c_data["estates"][np.argmax(p_evals_2)]

    aklt_mc_init["p2_evals"] = p_evals_list
    aklt_mc_init["eigenenergies"] = evals[1:]
    aklt_mc_init["psi_max"] = qt.Qobj(psi_max, dims=psi_aklt.dims)
    aklt_mc_init["p2_min"] = min(p_evals_list)
    aklt_mc_init["p2_max"] = p2_max[1]
    aklt_mc_init["eigenenergie_p2_max"] = p2_max[0]
except FileNotFoundError:
    aklt_mc_init["psi_rand"] = qt.rand_ket(psi_aklt.dims[0])
    logger.warning("AKLT excited-state input is missing")

output = args.data_root / "aklt_propagation" / "monte_carlo" / f"aklt_mc_init_{n}{postfix}.p"
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("wb") as file:
    pickle.dump(aklt_mc_init, file)
logger.info("Wrote AKLT initialization to %s", output)
