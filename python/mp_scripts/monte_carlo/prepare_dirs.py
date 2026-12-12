import os
import argparse

parser = argparse.ArgumentParser(description="Prepare directories")
parser.add_argument("batch_size", help="The size of each batch", type=int)
parser.add_argument("run_numbers", help="The total number of runs", type=int)
parser.add_argument(
    "--prefix", help="The prefix of the directories", type=str, default="mc_runs"
)
args = parser.parse_args()

batch_size = args.batch_size
run_numbers = args.run_numbers
prefix = args.prefix

no_batches = -(run_numbers // -batch_size)

for i in range(no_batches):
    try:
        #dir_name = prefix + f"_#" + str(i+1).zfill(len(str(no_batches))) +f"_{i*batch_size}-{(i+1)*batch_size-1}"
        dir_name = prefix + f"_#" + str(i+1).zfill(4)
        os.mkdir(dir_name)
    except FileExistsError:
        pass

try:
    os.mkdir("slurm_output")
except FileExistsError:
    pass
