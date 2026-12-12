import qutip as qt
import jtools.qutip_tools as qtools
import h5py
import pickle
import numpy as np
import argparse
import time
from datetime import datetime as dt

print("Imports done")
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
print("Reading init data")
with open(
    f"/home/jlangbehn/local_scratch/ising_reservoir/pickle/mg_propagation/monte_carlo/mg_mc_init_{n}{postfix}.p",
    "rb",
) as file:
    init_dict = pickle.load(file)

psi_0 = init_dict["psi_max"]
h_mg = init_dict["h_mg"]
psi_v1 = init_dict["psi_v1"]
psi_v2 = init_dict["psi_v2"]
jump_list = init_dict["jump_list"]

p1_max = init_dict.get("p1_max", -1)
min_overlap = init_dict.get("p1_min", -1)
eigenenergie_p1_max = init_dict.get("eigenenergie_p1_max", -1)


rho_v1 = qt.ket2dm(psi_v1)
rho_v2 = qt.ket2dm(psi_v2)

e_ops = [rho_v1, rho_v2]
e_ops_names = ["rho_v1", "rho_v2"]
e_ops_multiplicity = [1, 1]
for key in ["proj_gs", "p0_list","p1_list","p05_list","p15_list"]:
    try:
        extra_e_ops = init_dict[key]
        if isinstance(extra_e_ops, qt.Qobj):
            extra_e_ops = [extra_e_ops]
        elif isinstance(extra_e_ops, list):
            pass
        else:
            raise ValueError
        e_ops += extra_e_ops
        e_ops_names.append(key)
        e_ops_multiplicity.append(len(extra_e_ops))
        print(f"Including e_ops: \t {key}")
    except KeyError:
        pass


num_traj = 1
gamma = 0.1
overlap_goal = 1e-2

# gap_estimate = 0.1666666666666496 * gamma / 10
gap_estimate = 0.006 * gamma / 10
t_max = -np.log(overlap_goal) / gap_estimate
t_list = np.linspace(0, t_max, 10000)

t_max = 20000
t_list_me = np.linspace(0, t_max, 1000)
print(f"Starting array index {mc_ind} of job {job_id}")
print(f"P2 min overlap: {min_overlap}")
print(f"t max: {t_max}")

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

hdf5_path = f"/home/jlangbehn/local_scratch/ising_reservoir/pickle/mg_propagation/monte_carlo/n_{n}/gamma_{gamma:.1f}{postfix}/"
hdf5_path += mc_dir + f"mc_{n}_{gamma}_#{mc_ind}.hdf5"
with h5py.File(hdf5_path, "w") as f:
    f.attrs["mc_ind"] = mc_ind
    f.attrs["job_id"] = job_id
    f.attrs["e_ops_names"] = e_ops_names
    f.attrs["e_ops_multiplicity"] = e_ops_multiplicity
    for key, value in attrs_dict.items():
        f.attrs[key] = value
    f.create_dataset("t_list", data=t_list)
    dset = f.create_dataset("psi_0", data=psi_0)
    dset.attrs["p1_max"] = p1_max
    dset.attrs["eigenenergie_p1_max"] = eigenenergie_p1_max
    opts_grp = f.create_group("opts")
    for key, value in opts_dict.items():
        opts_grp.create_dataset(key, data=value)


def h_pbar_func(t, args):
    pbar = args["pbar"]
    pbar.update(t)
    return 0


if progress_bar:
    h_mg = [h_mg, [0 * h_mg, h_pbar_func]]
    pbar = qtools.MyTextProgressBar(chunk_size=1, replace=False)
    pbar.start(t_max)
    pbar_args = {"pbar": pbar}
else:
    pbar_args = {}

t1_prepare = time.time()
t0_mc = t1_prepare

print("Starting monte carlo @ ", dt.now())

mc_result = qt.mcsolve(
    h_mg,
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
