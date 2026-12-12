#!/bin/bash
#
#SBATCH --time=0-01:00:00                    # Runtime in DAYS-HH:MM:SS format
#
#SBATCH --ntasks=1                           # Number of processes
#SBATCH --cpus-per-task=8                    # Number of cores
#SBATCH --mem-per-cpu=8G                    # Memory per cpu in MB (see also --mem)
#
#SBATCH --chdir=/scratch/jlangbehn
#
#SBATCH --mail-user=jlangbehn@physik.fu-berlin.de # Email to which notifications will be sent
#SBATCH --mail-type=ALL                      # Type of email notification: BEGIN,END,FAIL,ALL

#SBATCH --output=/home/jlangbehn/local_scratch/ising_reservoir/pickle/aklt_excited_states/slurm_%A_AKLT_excited_states.out

n=3
python3 -u ~/documents/uni/promotion/ising-reservoir/python/mp_scripts/aklt_excited_states.py -n $n
