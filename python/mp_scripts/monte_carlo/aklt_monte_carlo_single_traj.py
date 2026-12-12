import logging

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

import qutip as qt
from pathlib import Path

from trajectory_output import SOLVER_OPTIONS, solve_trajectory, write_trajectory
import h5py
import pickle
import numpy as np
import argparse
import time

t0_prepare = time.time()

parser = argparse.ArgumentParser(description="Run a single monte carlo trajectory")
parser.add_argument("mc_ind", help="Index of the trajectory", type=int)
parser.add_argument("n", help="Length of the chain", type=int)
parser.add_argument("-job_id", help="Id of the slurm job", type=int, default=-1)
parser.add_argument("-gamma", help="dissipation strength", type=float, default=0.1)
parser.add_argument("-postfix", help="Custom name", type=str, default="")
parser.add_argument("--data-dir", type=Path, default=Path("/home/jlangbehn/local_scratch/ising_reservoir/pickle/aklt_propagation/monte_carlo"), help="Directory holding initialization and trajectory data")
parser.add_argument("--seed", type=int, help="Replayable unsigned 64-bit random seed")
args = parser.parse_args()

mc_ind = args.mc_ind
n = args.n
job_id = args.job_id
gamma = args.gamma
postfix = args.postfix
if postfix and not postfix.startswith("_"):
    postfix = "_" + postfix
logger.info('Postfix: %s', postfix)

batch_size = 1000

with open(
    args.data_dir / f"aklt_mc_init_{n}{postfix}.p",
    "rb",
) as file:
    init_dict = pickle.load(file)

h_aklt = init_dict["h_aklt"]
psi_aklt = init_dict["psi_aklt"]
jump_list = init_dict["jump_list"]

rho_aklt = qt.ket2dm(psi_aklt)
e_ops = [rho_aklt]

if "psi_max" in init_dict:
    psi_0 = init_dict["psi_max"]
elif "psi_rand" in init_dict:
    logger.info('No initial state (psi max) found. Using the provided random sate.')
    psi_0 = init_dict["psi_rand"]
elif "psi_0" in init_dict:
    logger.info('No initial state (psi max, psi rand) found. Using custom state psi_0.')
    psi_0 = init_dict["psi_0"]
else:
    logger.info('No initial state found!')
    raise ValueError

try:
    logger.info('Including projection expectation values')
    p0_list = init_dict["p0_list"]
    p1_list = init_dict["p1_list"]
    p2_list = init_dict["p2_list"]
    e_ops.extend([*p0_list, *p1_list, *p2_list])
except KeyError:
    logger.info('Without projection expectation values')

min_overlap = init_dict.get("p2_min", -1)
p2_max = init_dict.get("p2_max", -1)
eigenenergie_p2_max = init_dict.get("eigenenergie_p2_max", -1)


num_traj = 1
overlap_goal = 1e-2

gap_estimate = 0.003734156385165801 * gamma / 10
t_max = -np.log(overlap_goal) / gap_estimate
t_list = np.linspace(0, t_max, 10000)
logger.info('Starting array index %s of job %s', mc_ind, job_id)
logger.info('P2 min overlap: %s', min_overlap)
logger.info('t max: %s', t_max)
logger.info('gamma: %.1f', gamma)

attrs_dict = {
    "n": n,
    "num_traj": num_traj,
    "gamma": gamma,
    "overlap_goal": overlap_goal,
    "min_overlap": min_overlap,
    "gap_estimate": gap_estimate,
    "t_max": t_max,
    "t_len": len(t_list),
}

mc_dir_no = mc_ind // batch_size
mc_dir = f"mc_runs_#{str(mc_dir_no+1).zfill(4)}/"

hdf5_path = args.data_dir / f"n_{n}" / f"gamma_{gamma:.1f}{postfix}" / mc_dir / f"mc_{n}_{gamma}_#{mc_ind}.hdf5"
t0_mc = time.time()
logger.info("Starting AKLT Monte Carlo trajectory")
result, seed = solve_trajectory(
    h_aklt, psi_0, t_list, [np.sqrt(gamma) * jump for jump in jump_list], e_ops, args.seed
)
t0_write_out = time.time()
with h5py.File(hdf5_path, "w") as f:
    f.attrs["mc_ind"] = mc_ind
    f.attrs["job_id"] = job_id
    f.attrs["start_time"] = time.time()
    for key, value in attrs_dict.items():
        f.attrs[key] = value
    f.create_dataset("t_list", data=t_list)
    dset = f.create_dataset("psi_0", data=psi_0.full())
    dset.attrs["p2_max"] = p2_max
    dset.attrs["eigenenergie_p2_max"] = eigenenergie_p2_max
    opts_grp = f.create_group("opts")
    for key, value in SOLVER_OPTIONS.items():
        opts_grp.create_dataset(key, data=value)

    f.attrs["t_prepare"] = t0_mc - t0_prepare
    f.attrs["t_mc"] = t0_write_out - t0_mc
    write_trajectory(f, result, seed)

t1_write_out = time.time()

logger.info("Wrote AKLT trajectory %d to %s", mc_ind, hdf5_path)
logger.info('preparation time: \t %.2fs', t0_mc - t0_prepare)
logger.info('monte carlo time: \t %.2fs', t0_write_out - t0_mc)
logger.info('write out time: \t %.2fs', t1_write_out - t0_write_out)
logger.info('TOTAL: \t %.2fs', t1_write_out - t0_prepare)
