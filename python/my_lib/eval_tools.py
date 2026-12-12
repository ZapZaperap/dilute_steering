import logging

logger = logging.getLogger(__name__)

import numpy as np
import jtools.qutip_tools as qtools
import h5py


def write_pp_monte_carlo(
    base_path,
    n,
    no_runs=20000,
    no_resamplings=500,
    batch_size=1000,
    gamma=0.1,
    postfix=None,
):
    if postfix is None:
        postfix = ""
    if postfix and not postfix.startswith("_"):
        postfix = "_" + postfix
    if not base_path.endswith("/"):
        base_path += "/"
    pp_path = base_path + f"n_{n}/gamma_{gamma:.1f}{postfix}/pp_{n}.hdf5"

    expect_mc = []
    run_times = []
    col_times_flat = []
    col_count = []

    final_state = 0
    final_dm = 0

    file_count = 0

    logger.info("Reading up to %d trajectories from %s", no_runs, base_path)
    for mc_ind in range(no_runs):
        mc_dir_no = mc_ind // batch_size
        mc_dir = (
            f"n_{n}/gamma_{gamma:.1f}{postfix}/mc_runs_#{str(mc_dir_no + 1).zfill(4)}/"
        )
        hdf5_path = base_path + mc_dir + f"mc_{n}_{gamma:.1f}_#{mc_ind}.hdf5"
        try:
            with h5py.File(hdf5_path, "r") as f:
                file_count += 1
                if mc_ind == 0:
                    t_list = f["t_list"][()]
                    gamma = f.attrs["gamma"]
                    try:
                        e_ops_names = f.attrs["e_ops_names"]
                        e_ops_multiplicity = f.attrs["e_ops_multiplicity"]
                    except KeyError:
                        logger.debug('No e_ops names found')
                        pass
                try:
                    expect_mc.append(f["expect"][0, :, :])
                    run_times.append(f.attrs["t_mc"])
                    col_times_flat += list(f["col_times"][0, :])
                    col_count.append(len(f["col_times"][0, :]))
                    final_state += f["final_state"][0, :, 0]
                    final_dm += np.outer(
                        f["final_state"][0, :, 0], f["final_state"][0, :, 0].conj()
                    )

                except KeyError:
                    logger.debug("Skipping incomplete trajectory %s", hdf5_path)
        except FileNotFoundError:
            pass
    final_state /= np.linalg.norm(final_state)
    final_dm /= np.trace(final_dm)
    traj_count = len(expect_mc)
    logger.info("Read %d complete trajectories from %d files", traj_count, file_count)
    expect_mc = np.swapaxes(expect_mc, 0, 1)
    # Data now in shape: (exp ind, traj ind, t ind)

    expect_mean = np.zeros(shape=(expect_mc.shape[0], expect_mc.shape[2]))
    expect_std = np.zeros(shape=(expect_mc.shape[0], expect_mc.shape[2]))
    for i_expect, c_expect in enumerate(expect_mc):
        logger.debug('Resampling expectation value # %s', i_expect + 1)
        resampled_mean, resampled_std = qtools.resample_trajectories(
            c_expect, no_resamplings
        )
        expect_mean[i_expect] = resampled_mean
        expect_std[i_expect] = resampled_std
    logger.info("Writing aggregated trajectories to %s", pp_path)
    with h5py.File(pp_path, "w") as f:
        f.attrs["n"] = n
        f.attrs["file_count"] = file_count
        f.attrs["traj_count"] = traj_count
        f.attrs["e_ops_names"] = e_ops_names
        f.attrs["e_ops_multiplicity"] = e_ops_multiplicity
        f.create_dataset("expect_mc", data=expect_mc)
        f.create_dataset("expect_mean", data=expect_mean)
        f.create_dataset("expect_std", data=expect_std)
        f.create_dataset("run_times", data=run_times)
        f.create_dataset("col_times_flat", data=col_times_flat)
        f.create_dataset("t_list", data=t_list)
        f.create_dataset("final_state", data=final_state)
        f.create_dataset("final_dm", data=final_dm)


def read_pp_monte_carlo(base_path, n, gamma=0.1, postfix=None):
    if postfix is None:
        postfix = ""
    if postfix and not postfix.startswith("_"):
        postfix = "_" + postfix
    if not base_path.endswith("/"):
        base_path += "/"
    pp_path = base_path + f"n_{n}/gamma_{gamma:.1f}{postfix}/pp_{n}.hdf5"
    out_dict = {}
    logger.debug("Reading aggregated trajectories from %s", pp_path)
    with h5py.File(pp_path, "r") as f:
        out_dict["file_count"] = f.attrs["file_count"]
        out_dict["traj_count"] = f.attrs["traj_count"]
        out_dict["expect_mc"] = f["expect_mc"][()]
        out_dict["expect_mean"] = f["expect_mean"][()]
        out_dict["expect_std"] = f["expect_std"][()]
        out_dict["run_times"] = f["run_times"][()]
        out_dict["col_times_flat"] = f["col_times_flat"][()]
        out_dict["t_list"] = f["t_list"][()]

        try:
            out_dict["final_state"] = f["final_state"][()]
            out_dict["final_dm"] = f["final_dm"][()]
        except KeyError:
            pass
    return out_dict
