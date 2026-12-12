import qutip as qt
import jtools.qutip_tools as qtools
import h5py
import pickle
import numpy as np
import argparse
import time
from datetime import datetime as dt

t0_prepare = time.time()

parser = argparse.ArgumentParser(description="Run a single monte carlo trajectory")
parser.add_argument("mc_ind", help="Index of the trajectory", type=int)
parser.add_argument("n", help="Length of the chain", type=int)
parser.add_argument("-job_id", help="Id of the slurm job", type=int, default=-1)
parser.add_argument("-gamma", help="dissipation strength", type=float, default=0.1)
parser.add_argument("-postfix", help="Custom name", type=str, default="")
args = parser.parse_args()

mc_ind = args.mc_ind
n = args.n
job_id = args.job_id
gamma = args.gamma
postfix = args.postfix
if postfix and not postfix.startswith("_"):
    postfix = "_" + postfix
print(f"Postfix: {postfix}")

batch_size = 1000
progress_bar = True

with open(
    f"/home/jlangbehn/local_scratch/ising_reservoir/pickle/aklt_propagation/monte_carlo/aklt_mc_init_{n}{postfix}.p",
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
    print("No initial state (psi max) found. Using the provided random sate.")
    psi_0 = init_dict["psi_rand"]
elif "psi_0" in init_dict:
    print("No initial state (psi max, psi rand) found. Using custom state psi_0.")
    psi_0 = init_dict["psi_0"]
else:
    print("No initial state found!")
    raise ValueError

try:
    print("Including projection expectation values")
    p0_list = init_dict["p0_list"]
    p1_list = init_dict["p1_list"]
    p2_list = init_dict["p2_list"]
    e_ops += p0_list + p1_list + p2_list
except KeyError:
    print("Without projection expectation values")

min_overlap = init_dict.get("p2_min", -1)
p2_max = init_dict.get("p2_max", -1)
eigenenergie_p2_max = init_dict.get("eigenenergie_p2_max", -1)


num_traj = 1
overlap_goal = 1e-2

gap_estimate = 0.003734156385165801 * gamma / 10
t_max = -np.log(overlap_goal) / gap_estimate
t_list = np.linspace(0, t_max, 10000)
print(f"Starting array index {mc_ind} of job {job_id}")
print(f"P2 min overlap: {min_overlap}")
print(f"t max: {t_max}")
print(f"gamma: {gamma:.1f}")

opts_dict = {
    "average_expect": False,
    "store_final_state": True,
    "num_cpus": 1,
    "ntraj": num_traj,
}
opts = qt.Options()
for key, value in opts_dict.items():
    opts.__setattr__(key, value)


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

hdf5_path = f"/home/jlangbehn/local_scratch/ising_reservoir/pickle/aklt_propagation/monte_carlo/n_{n}/gamma_{gamma:.1f}{postfix}/"
hdf5_path += mc_dir + f"mc_{n}_{gamma}_#{mc_ind}.hdf5"
with h5py.File(hdf5_path, "w") as f:
    f.attrs["mc_ind"] = mc_ind
    f.attrs["job_id"] = job_id
    f.attrs["start_time"] = time.time()
    for key, value in attrs_dict.items():
        f.attrs[key] = value
    f.create_dataset("t_list", data=t_list)
    dset = f.create_dataset("psi_0", data=psi_0)
    dset.attrs["p2_max"] = p2_max
    dset.attrs["eigenenergie_p2_max"] = eigenenergie_p2_max
    opts_grp = f.create_group("opts")
    for key, value in opts_dict.items():
        opts_grp.create_dataset(key, data=value)


def h_pbar_func(t, args):
    pbar = args["pbar"]
    pbar.update(t)
    return 0


if progress_bar:
    h_aklt = [h_aklt, [0 * h_aklt, h_pbar_func]]
    pbar = qtools.MyTextProgressBar(chunk_size=1, replace=False)
    pbar.start(t_max)
    pbar_args = {"pbar": pbar}
else:
    pbar_args = {}

t1_prepare = time.time()
t0_mc = t1_prepare

print("Staring monte carlo @ ", dt.now())
mc_result = qt.mcsolve(
    h_aklt,
    psi_0,
    t_list,
    c_ops=[np.sqrt(gamma) * x for x in jump_list],
    e_ops=e_ops,
    progress_bar=None,
    options=opts,
    ntraj=num_traj,
    args=pbar_args,
)
t1_mc = time.time()
t0_write_out = t1_mc

with h5py.File(hdf5_path, "a") as f:
    f.attrs["t_prepare"] = t1_prepare - t0_prepare
    f.attrs["t_mc"] = t1_mc - t0_mc
    f.create_dataset("seeds", data=mc_result.seeds)
    f.create_dataset("expect", data=mc_result.expect)
    f.create_dataset(
        "final_state", data=[x.data.toarray() for x in mc_result.final_state]
    )
    f.create_dataset("col_times", data=mc_result.col_times)
    f.create_dataset("col_which", data=mc_result.col_which)

t1_write_out = time.time()

print(f"MC #{mc_ind} done!")
print(f"\t preparation time: \t {(t1_prepare - t0_prepare):.2f}s")
print(f"\t monte carlo time: \t {(t1_mc - t0_mc):.2f}s")
print(f"\t write out time: \t {(t1_write_out - t0_write_out):.2f}s")
print(f"\t TOTAL: \t {(t1_write_out - t0_prepare):.2f}s")
