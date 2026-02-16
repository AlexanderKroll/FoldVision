#!/bin/bash
#PBS -l walltime=47:59:00
#PBS -l select=1:ncpus=4:ngpus=1:mem=128GB:accelerator_model=rtx6000
#PBS -A ProteinTransform
#PBS -N evaluate_foldvision_PTEN
#PBS -j oe
#PBS -o "evaluate_PTEN.log"
#PBS -r y
#PBS -m ae
#PBS -M alkro105@hhu.de

cd /gpfs/project/projects/ProteinTransform/foldvision
module load Python/3.8.3 


PYTHONPATH=. python scripts/evaluate.py \
  --data_path /gpfs/scratch/alkro105/foldvision_github/PTEN_activity \
  --encoder_id /gpfs/scratch/alkro105/models--AlexanderKroll--foldvision-encoder/snapshots/6a7548845c79b9c9a65a9de8048abcc3f9c10383 \
  --csv /gpfs/project/projects/ProteinTransform/foldvision/data/PTEN/pten_activity_single_mutations_test.csv \
  --task_name PTEN_activtiy \
  --checkpoint /gpfs/project/projects/ProteinTransform/foldvision/checkpoints/best_PTEN_activtiy_regression.pt \
  --batch_size 18  \
  --n_preds 2 \
  --num_workers 4