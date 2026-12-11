#!/bin/bash
# Job batch pour le projet. Usage :  sbatch scripts/run.sbatch ./build/bench_attention -k all -n 1024
# La sortie est écrite dans attention-<jobid>.out, dans le dossier d'où vous soumettez.
#SBATCH --job-name=attention
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8GB
#SBATCH --time=00:30:00
#SBATCH --output=attention-%j.out

"$@"
