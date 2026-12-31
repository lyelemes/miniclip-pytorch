#!/bin/bash
for layers in 2 4 6 12; do
  for seed in 100 101 102; do
    sbatch run.sh configs/lit.yaml train.lr=5e-4 train.epochs=30 model.text.num_layers=$layers seed=$seed
  done
done