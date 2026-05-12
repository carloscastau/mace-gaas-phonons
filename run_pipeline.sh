#!/bin/bash
# Pipeline de MLIP para GaAs (MACE + Phonopy)
# Autor: Kilo & Sorlac

# Detener el script si ocurre cualquier error
set -e

echo "======================================="
echo "     INICIANDO PIPELINE DE MLIP"
echo "======================================="

echo ""
echo "[1/4] Extrayendo datos crudos a XYZ..."
# Este script ahora busca en data/raw/ y guarda en data/processed/
python3 src/extract_dft_data.py

echo ""
echo "[2/4] Dividiendo datos (K-Fold)..."
# Divide el archivo consolidado en train, valid y test
python3 src/kfold_split.py --input "data/processed/all_data_GaAs.xyz" --bins 5

echo ""
echo "[3/4] Entrenando modelo MACE..."
# NOTA: Usamos REF_energy y REF_forces para que coincidan con el dataset procesado
mace_run_train \
  --name="GaAs_real_data" \
  --train_file="data/processed/train_GaAs.xyz" \
  --valid_file="data/processed/valid_GaAs.xyz" \
  --test_file="data/processed/test_GaAs.xyz" \
  --energy_key="REF_energy" \
  --forces_key="REF_forces" \
  --E0s="average" \
  --model="MACE" \
  --num_interactions=2 \
  --num_channels=32 \
  --max_L=1 \
  --r_max=5.0 \
  --max_num_epochs=100 \
  --device="cpu" \
  --model_dir="models" \
  --checkpoints_dir="models/checkpoints" \
  --results_dir="results"

echo ""
echo "[4/4]  Validando Fonones..."
# Buscamos el modelo compilado generado por el paso anterior
MODEL_PATH="models/GaAs_real_data_compiled.model"
if [ ! -f "$MODEL_PATH" ]; then
    echo "[WARN] Modelo compilado no encontrado, intentando con modelo raw..."
    MODEL_PATH="models/GaAs_real_data.model"
fi

python3 src/phonon_validation.py \
  --model "$MODEL_PATH" \
  --output "results/figures/GaAs_phonon_bands.pdf"

echo ""
echo "======================================="
echo "  PIPELINE COMPLETADO CON ÉXITO"
echo "======================================="