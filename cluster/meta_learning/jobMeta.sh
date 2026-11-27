#!/bin/bash
#SBATCH --cpus-per-task=5  # Refer to cluster's documentation for the right CPU/GPU ratio
#SBATCH --mem=180000M       # Memory proportional to GPUs: 32000 Cedar, 47000 Béluga, 64000 Graham.
#SBATCH --time=0-00:20:00     # DD-HH:MM:SS

module load python/3.10.2 cuda cudnn

SOURCEDIR=~/jga

# Prepare virtualenv
source ~/ENV/bin/activate
# You could also create your environment here, on the local storage ($SLURM_TMPDIR), for better performance. See our docs on virtual environments.

# Start training
python $SOURCEDIR/meta_aprendizado.py
