#!/bin/bash
# Pipeline de MLIP para GaAs (MACE + Phonopy)

echo "======================================="
echo "  🚀 INICIANDO PIPELINE DE MLIP"
echo "======================================="

echo ""
echo "[1/4] Extrayendo datos crudos a XYZ..."
python3 src/extract_dft_data.py

echo ""
echo "[2/4] Dividiendo datos (K-Fold)..."
python3 src/kfold_split.py --input data/processed/all_data_GaAs.xyz --bins 5

echo ""
echo "[3/4] Entrenando modelo MACE..."
mace_run_train \
  --name="GaAs_real_data" \
  --train_file="data/processed/train_GaAs.xyz" \
  --valid_file="data/processed/valid_GaAs.xyz" \
  --test_file="data/processed/test_GaAs.xyz" \
  --energy_key="energy" \
  --forces_key="forces" \
  --E0s="average" \
  --model="MACE" \
  --num_interactions=2 \
  --num_channels=32 \
  --max_L=1 \
  --r_max=5.0 \
  --max_num_epochs=100 \
  --device=cpu \
  --model_dir="models"

echo ""
echo "[4/4] Validando Fonones..."
python3 src/phonon_validation.py \
  --model models/GaAs_real_data_compiled.model \
  --output results/figures/GaAs_phonon_bands.pdf

echo ""
echo "✨ PIPELINE COMPLETADO CON ÉXITO ✨"
