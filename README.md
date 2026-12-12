# Ising Reservoir

Research code for dissipative preparation of quantum spin-chain states, including the AKLT and Majumdar–Ghosh models. This repository is a reviewed migration of the original FU Berlin GitLab project.

- `python/my_lib/` contains the models and trajectory analysis helpers.
- `python/mp_scripts/` contains spectra, gap estimation, and trajectory scripts.

The Python code uses NumPy, SciPy, QuTiP, h5py, and the companion `jtools` package. Install the companion package into the same environment before using the analysis helpers.

Historical datasets are external inputs. The trajectory scripts store results in HDF5.
