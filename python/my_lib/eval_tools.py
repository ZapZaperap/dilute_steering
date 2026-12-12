import logging
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from jtools import qutip_tools as qtools


logger = logging.getLogger(__name__)


def _run_directory(base_path, n, gamma, postfix):
    postfix = postfix or ""
    if postfix and not postfix.startswith("_"):
        postfix = "_" + postfix
    return Path(base_path) / f"n_{n}" / f"gamma_{gamma:.1f}{postfix}"


def write_pp_monte_carlo(
    base_path,
    n,
    no_runs=20000,
    no_resamplings=500,
    batch_size=1000,
    gamma=0.1,
    postfix=None,
):
    """Aggregate complete trajectories on a common time grid."""
    run_directory = _run_directory(base_path, n, gamma, postfix)
    pp_path = run_directory / f"pp_{n}.hdf5"

    expect_mc = []
    run_times = []
    col_times_flat = []
    final_state = 0
    final_dm = 0
    file_count = 0
    t_list = None
    observable_attributes = {}

    logger.info("Reading up to %d trajectories from %s", no_runs, base_path)
    for mc_ind in range(no_runs):
        mc_dir_no = mc_ind // batch_size
        mc_dir = run_directory / f"mc_runs_#{mc_dir_no + 1:04d}"
        hdf5_path = mc_dir / f"mc_{n}_{float(gamma)}_#{mc_ind}.hdf5"
        try:
            with h5py.File(hdf5_path, "r") as f:
                file_count += 1
                times = f["t_list"][()]
                expectations = f["expect"][0, :, :]
                runtime = f.attrs["t_mc"]
                collapse_times = f["col_times"][0, :]
                state = f["final_state"][0, :, 0]
                attributes = {key: f.attrs[key] for key in ("e_ops_names", "e_ops_multiplicity") if key in f.attrs}
        except FileNotFoundError:
            continue
        except KeyError:
            logger.debug("Skipping incomplete trajectory %s", hdf5_path)
            continue

        if t_list is None:
            t_list = times
            observable_attributes = attributes
        elif (
            not np.array_equal(times, t_list)
            or expectations.shape != expect_mc[0].shape
            or state.shape != final_state.shape
            or attributes.keys() != observable_attributes.keys()
            or any(not np.array_equal(value, observable_attributes[key]) for key, value in attributes.items())
        ):
            raise ValueError(f"{hdf5_path} differs from the first trajectory in grid, dimensions, or observables")
        expect_mc.append(expectations)
        run_times.append(runtime)
        col_times_flat.extend(collapse_times)
        final_state += state
        final_dm += np.outer(state, state.conj())

    if not expect_mc:
        raise ValueError(f"No complete trajectories found in {run_directory}")
    state_norm = np.linalg.norm(final_state)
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
    with tempfile.TemporaryDirectory(dir=run_directory) as directory:
        temporary_path = Path(directory) / pp_path.name
        with h5py.File(temporary_path, "w") as f:
            f.attrs.update(observable_attributes)
            f.attrs["n"] = n
            f.attrs["file_count"] = file_count
            f.attrs["traj_count"] = traj_count
            f.create_dataset("expect_mc", data=expect_mc)
            f.create_dataset("expect_mean", data=expect_mean)
            f.create_dataset("expect_std", data=expect_std)
            f.create_dataset("run_times", data=run_times)
            f.create_dataset("col_times_flat", data=col_times_flat)
            f.create_dataset("t_list", data=t_list)
            if state_norm:
                f.create_dataset("final_state", data=final_state / state_norm)
            f.create_dataset("final_dm", data=final_dm)
        os.replace(temporary_path, pp_path)


def read_pp_monte_carlo(base_path, n, gamma=0.1, postfix=None):
    """Read an aggregate produced by the trajectory postprocessor."""
    pp_path = _run_directory(base_path, n, gamma, postfix) / f"pp_{n}.hdf5"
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

        for key in ("final_state", "final_dm"):
            if key in f:
                out_dict[key] = f[key][()]
    return out_dict
