"""QuTiP 5 solver and HDF5 output for the single-trajectory runners."""

import logging
import secrets

import numpy as np
import qutip as qt

logger = logging.getLogger(__name__)

SOLVER_OPTIONS = {
    "keep_runs_results": True,
    "store_final_state": True,
    "progress_bar": "",
}


def solve_trajectory(hamiltonian, initial_state, times, jump_ops, observables, seed):
    """Run one trajectory and return its replayable integer seed."""
    if seed is None:
        seed = secrets.randbits(64)
    if not 0 <= seed < 2**64:
        raise ValueError("The seed must be an unsigned 64-bit integer")

    logger.info("Solving trajectory with seed %d and %d time points", seed, len(times))
    result = qt.mcsolve(
        hamiltonian,
        initial_state,
        times,
        c_ops=jump_ops,
        e_ops=observables,
        ntraj=1,
        seeds=[seed],
        options=SOLVER_OPTIONS,
    )
    return result, seed


def write_trajectory(file, result, seed):
    """Write arrays with a leading trajectory axis for the evaluation reader."""
    file.create_dataset("seeds", data=np.array([seed], dtype=np.uint64))
    file.create_dataset("expect", data=np.swapaxes(result.runs_expect, 0, 1))
    file.create_dataset("final_state", data=[state.full() for state in result.runs_final_states])
    file.create_dataset("col_times", data=np.asarray(result.col_times, dtype=float))
    file.create_dataset("col_which", data=np.asarray(result.col_which, dtype=int))
