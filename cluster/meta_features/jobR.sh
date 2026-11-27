#!/bin/bash
#SBATCH --cpus-per-task=1  # Refer to cluster's documentation for the right CPU/GPU ratio
#SBATCH --mem=180000M       # Memory proportional to GPUs: 32000 Cedar, 47000 Béluga, 64000 Graham.
#SBATCH --time=2-00:00:00     # DD-HH:MM:SS

module load gcc/9.3.0 r/4.2.1

SOURCEDIR=~/jga

# Prepare virtualenv
source ~/ENV/bin/activate
# You could also create your environment here, on the local storage ($SLURM_TMPDIR), for better performance. See our docs on virtual environments.

# Start training
Rscript meta-features.R
