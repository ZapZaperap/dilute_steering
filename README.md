# Ising Reservoir

Research code for dissipative preparation of quantum spin-chain states, including the AKLT and Majumdar–Ghosh models. This repository is a reviewed migration of the original FU Berlin GitLab project.

- `python/my_lib/` contains the models and trajectory analysis helpers.
- `python/mp_scripts/` contains spectra, gap estimation, and trajectory scripts.

The Python code uses NumPy, SciPy, QuTiP, h5py, and the companion `jtools` package. Install the companion package into the same environment before using the analysis helpers.

Historical datasets are external inputs. The trajectory scripts store results in HDF5.

The AKLT and Majumdar–Ghosh single-trajectory runners use QuTiP 5. Pass `--data-dir` to select the directory containing the model's initialization pickle and pre-created run folders. Use `--seed` to replay a trajectory with the same model input and software versions. Each output stores the seed used by the solver.

The scripts log run progress to standard error. When calling the library from a notebook or another application, configure Python's `logging` module in that caller to display status messages or enable debug diagnostics.
