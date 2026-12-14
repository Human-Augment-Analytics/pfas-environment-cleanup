#!/bin/bash
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --qos=YOUR_QOS
#SBATCH --partition=cpu
#SBATCH --job-name=pyscf_screen
#SBATCH --ntasks=8
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --time=18:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Example SLURM submission for the gated PySCF screening run.
# Replace VENV_PYTHON with the path to a python interpreter that has
# pyscf, rdkit and pandas installed (e.g. a virtualenv), and IN_CSV /
# OUT_CSV with your input shard and output file.
#
# For large sets: split the input CSV into N shards and submit one job per
# shard (each with its own --output file), then concatenate the outputs.
# The script is resumable per output file, so an interrupted job can be
# relaunched with the identical command line without redoing completed rows.

export OMP_NUM_THREADS=8

VENV_PYTHON=/path/to/venv/bin/python
IN_CSV=input_seedset_969.csv
OUT_CSV=results_gated.csv

cd "$SLURM_SUBMIT_DIR"
exec "$VENV_PYTHON" -u pyscf_pfas_screening.py \
    --csv "$IN_CSV" \
    --pfas TFA \
    --basis 3-21g \
    --xc pbe \
    --nthreads 8 \
    --output "$OUT_CSV"
