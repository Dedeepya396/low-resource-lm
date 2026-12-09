#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --nodelist=gnode042
#SBATCH -A research
#SBATCH --cpus-per-gpu=9
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --output=output_fin_14b.txt
#SBATCH --mail-user=nemani.dedeepya@students.iiit.ac.in
#SBATCH --mail-type=ALL

source /home2/rushwik_18/Ded/A1/deid_final/bin/activate

cd ~/Ded/LMA/bonus

python train_nepali_bonus.py
