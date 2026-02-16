#!/bin/bash
#PBS -l walltime=47:59:00
#PBS -l select=1:ncpus=4:ngpus=1:mem=128GB:accelerator_model=a100:arch=zen3
#PBS -A ProteinTransform
#PBS -N train_foldvision_SPOT
#PBS -j oe
#PBS -o "train_SPOT.log"
#PBS -r y
#PBS -m ae
#PBS -M alkro105@hhu.de

cd /gpfs/project/projects/ProteinTransform/foldvision
module load Python/3.8.3 

PYTHONPATH=. python scripts/train_prot_smiles.py \
  --data_path /gpfs/scratch/alkro105/foldvision_github/SPOT \
  --encoder_id /gpfs/scratch/alkro105/models--AlexanderKroll--foldvision-encoder/snapshots/6a7548845c79b9c9a65a9de8048abcc3f9c10383 \
  --molformer_id /gpfs/scratch/alkro105/models--ibm--MoLFormer-XL-both-10pct/snapshots/7b12d946c181a37f6012b9dc3b002275de070314 \
  --resume /gpfs/project/projects/ProteinTransform/foldvision/checkpoints/best_SPOT_binary.pt \
  --train_csv data/SPOT/train_foldvision.csv \
  --val_csv data/SPOT/val_foldvision.csv  \
  --task binary \
  --task_name SPOT \
  --epochs 10 \
  --batch_size 16 \
  --num_workers 4 \
  --lr 0.00001 \
  --neg_weight 0.3 \
  --amp