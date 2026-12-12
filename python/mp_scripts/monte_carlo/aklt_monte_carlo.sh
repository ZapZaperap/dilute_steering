#!/bin/bash
#
#SBATCH --time=0-23:00:00                    # Runtime in DAYS-HH:MM:SS format
#
#SBATCH --ntasks=1                           # Number of processes
#SBATCH --cpus-per-task=1                    # Number of cores
#SBATCH --mem-per-cpu=400                    # Memory per cpu in MB (see also --mem)
#
#SBATCH --chdir=/scratch/jlangbehn
#
#SBATCH --mail-user=jlangbehn@physik.fu-berlin.de # Email to which notifications will be sent
#SBATCH --mail-type=ALL                      # Type of email notification: BEGIN,END,FAIL,ALL
#SBATCH --array=101-9999
#SBATCH --output=/scratch/jlangbehn/ising_reservoir/pickle/aklt_propagation/monte_carlo/n_10/gamma_0.1/slurm_output/slurm-%A_%a.out

offset=0
n=10
python3 -u ~/documents/uni/promotion/ising-reservoir/python/mp_scripts/monte_carlo/aklt_monte_carlo_single_traj.py $((offset + SLURM_ARRAY_TASK_ID)) $n -job_id $SLURM_JOB_ID
