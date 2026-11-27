#!/bin/bash
#SBATCH --cpus-per-task=4  # Refer to cluster's documentation for the right CPU/GPU ratio
#SBATCH --mem-per-cpu=8G       # Memory proportional to GPUs: 32000 Cedar, 47000 Béluga, 64000 Graham.
#SBATCH --time=7-00:00:00   # DD-HH:MM:SS

module load python/3.10.2 cuda cudnn

SOURCEDIR=~/jga

# Prepare virtualenv
source ~/ENV/bin/activate
# You could also create your environment here, on the local storage ($SLURM_TMPDIR), for better performance. See our docs on virtual environments.

# Start training
python $SOURCEDIR/resampleNONE.py
