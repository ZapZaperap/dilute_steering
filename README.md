# Ising Reservoir

Research code for dissipative preparation of quantum spin-chain states, including the AKLT and Majumdar–Ghosh models. This repository is a reviewed migration of the original FU Berlin GitLab project.

See the [paper preprint](https://arxiv.org/abs/2311.05258).

- `python/my_lib/` contains the models and trajectory analysis helpers.
- `python/mp_scripts/` contains spectra, gap estimation, and trajectory scripts.
- `python/majumdar_ghosh.ipynb` contains model checks and analysis of Majumdar–Ghosh results.
- `python/thesis_plots.ipynb` reproduces the random-MPS histogram and the AKLT gap figure.
- `mathematica/` contains symbolic calculations for the spin-chain models. Generated cells were stripped from the notebook sources.

The Python code uses NumPy, SciPy, QuTiP, h5py, and the companion `jtools` package. With the repositories cloned side by side, install the common environment with `python -m pip install -r ../jtools/requirements.txt ../jtools`.

Historical datasets are external inputs. The trajectory scripts store results in HDF5.

Start the Majumdar–Ghosh notebook from the `python/` directory. Set `ISING_RESERVOIR_DATA` in the kernel environment to the directory containing `mg_excited_states/` and `mg_propagation/`. It defaults to `pickle/` relative to the notebook working directory. When an aggregate is missing, the notebook can generate it from the per-trajectory files in that data directory.

The thesis notebook uses the same root for `random_mps.p` and `aklt_add_coherent/n3_alpha_gamma_s2x_half_zoom.p`. Set `ISING_RESERVOIR_PLOTS` to change the output root (default `plots/`), or `ISING_RESERVOIR_USETEX=1` for the original LaTeX styling.

Install `nbstripout` into the active environment and run `nbstripout --install --attributes .gitattributes` once per clone. The Git clean filter removes saved code outputs and execution counts when notebooks are staged.

The AKLT and Majumdar–Ghosh single-trajectory runners use QuTiP 5. Pass `--data-dir` to select the directory containing the model's initialization pickle and pre-created run folders. Use `--seed` to replay a trajectory with the same model input and software versions. Each output stores the seed used by the solver.

The corresponding `*_prepare_mc.py` scripts accept `--data-root` to select the root that contains the excited-state inputs and propagation directories. For direct script execution, add `python/my_lib/` to `PYTHONPATH` so those scripts can import the model modules.

The scripts log run progress to standard error. When calling the library from a notebook or another application, configure Python's `logging` module in that caller to display status messages or enable debug diagnostics.
