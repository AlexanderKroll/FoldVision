#!/bin/bash
#PBS -l walltime=47:59:00
#PBS -l select=1:ncpus=4:ngpus=1:mem=128GB:accelerator_model=a100
#PBS -A ProteinTransform
#PBS -N evaluate_foldvision_SPOT
#PBS -j oe
#PBS -o "evaluate_SPOT.log"
#PBS -r y
#PBS -m ae
#PBS -M alkro105@hhu.de

cd /gpfs/project/projects/ProteinTransform/foldvision
module load Python/3.8.3 


PYTHONPATH=. python scripts/evaluate_prot_smiles.py \
  --data_path /gpfs/scratch/alkro105/foldvision_github/SPOT \
  --csv data/SPOT/val_foldvision.csv \
  --task binary \
  --checkpoint /gpfs/project/projects/ProteinTransform/foldvision/checkpoints/best_SPOT_binary.pt \
  --batch_size 18  \
  --n_preds 2 \
  --num_workers 4
