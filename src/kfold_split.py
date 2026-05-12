#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 2: División K-Fold Cross-Validation Estratificada para MACE.

Este script lee un archivo .xyz extenso con configuraciones de GaAs
y lo divide en conjuntos de entrenamiento, validación y prueba de forma
estratificada según el grado de deformación geométrica (volumen/strain).

Esto asegura que cada split tenga representación de todas las regiones
del espacio de configuraciones, evitando que el conjunto de prueba contenga
 solo configuraciones extremas o solo no deformadas.

Estrategia:
  1. Leer todas las estructuras y extraer el strain (deformación) de los metadatos.
  2. Binizar el espacio de strain en K grupos (ej. 5 bins).
  3. Para cada bin, dividir proporcionalmente en train/val/test.
  4. Guardar los tres archivos .xyz.

Dependencias: ase, numpy

Autor: Kilo (Experto en MLIP)
Fecha: 2026-05-12
"""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
from ase.io import read, write


def load_structures(xyz_path: str) -> Tuple[List, np.ndarray, List[str]]:
    """
    Carga estructuras desde archivo .xyz y extrae metadatos de strain.

    Args:
        xyz_path: Ruta al archivo .xyz.

    Returns:
        Tuple de (estructuras, strains_array, config_types).
    """
    if not Path(xyz_path).exists():
        raise FileNotFoundError(f"No se encuentra {xyz_path}")

    print(f"[INFO] Cargando estructuras desde {xyz_path}...")
    frames = read(xyz_path, index=":")
    print(f"[INFO] {len(frames)} estructuras cargadas.")

    strains = []
    config_types = []

    for i, atoms in enumerate(frames):
        # Extraer strain de los metadatos (preferido) o de config_type
        strain = atoms.info.get('strain', None)

        if strain is None:
            # Fallback: intentar extraer de config_type
            ct = atoms.info.get('config_type', 'unknown')
            config_types.append(ct)

            # Inferir strain desde config_type si sigue patrón "volume_X"
            if 'volume_' in ct or 'fonones_a_' in ct:
                # Ejemplo: "volume_0.98" -> strain = -0.02
                try:
                    # Asumir que config_type contiene factor de volumen
                    parts = ct.split('_')
                    for part in parts:
                        if part.replace('.', '').replace('-', '').isdigit():
                            volume_factor = float(part)
                            strain = volume_factor - 1.0
                            break
                except Exception:
                    pass
        else:
            config_types.append(atoms.info.get('config_type', 'unknown'))

        strains.append(strain if strain is not None else 0.0)

    strains = np.array(strains)
    print(f"[INFO] Rango de strain: [{strains.min():.4f}, {strains.max():.4f}]")

    return frames, strains, config_types


def create_stratified_split(
    frames: List,
    strains: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    n_bins: int = 5,
    seed: int = 42
) -> Dict[str, List]:
    """
    Crea división estratificada por bins de strain.

    Args:
        frames: Lista de estructuras ASE.
        strains: Array NumPy con valores de strain para cada estructura.
        train_ratio: Proporción para entrenamiento.
        val_ratio: Proporción para validación.
        test_ratio: Proporción para prueba.
        n_bins: Número de bins para estratificar.
        seed: Semilla aleatoria.

    Returns:
        Diccionario con listas de estructuras por split.
    """
    assert train_ratio + val_ratio + test_ratio == 1.0, \
        "Las proporciones deben sumar 1.0"

    rng = np.random.default_rng(seed)

    # Crear bins de strain
    bins = np.linspace(strains.min(), strains.max(), n_bins + 1)
    bin_indices = np.digitize(strains, bins) - 1  # 0-indexed
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    train_frames = []
    val_frames = []
    test_frames = []

    print(f"\n[INFO] División estratificada en {n_bins} bins de strain:")
    print(f"{'Bin':>4} | {'Rango strain':>20} | {'Total':>6} | {'Train':>6} | {'Val':>6} | {'Test':>6}")
    print("-" * 70)

    for bin_id in range(n_bins):
        # Obtener índices de este bin
        bin_mask = (bin_indices == bin_id)
        bin_indices_list = np.where(bin_mask)[0]

        if len(bin_indices_list) == 0:
            continue

        # Shuffle dentro del bin
        rng.shuffle(bin_indices_list)

        # Calcular divisiones
        n_bin = len(bin_indices_list)
        n_train = int(train_ratio * n_bin)
        n_val = int(val_ratio * n_bin)

        # Índices para este bin
        train_idx = bin_indices_list[:n_train]
        val_idx = bin_indices_list[n_train:n_train + n_val]
        test_idx = bin_indices_list[n_train + n_val:]

        # Añadir a los conjuntos
        train_frames.extend([frames[i] for i in train_idx])
        val_frames.extend([frames[i] for i in val_idx])
        test_frames.extend([frames[i] for i in test_idx])

        # Info del bin
        bin_min = bins[bin_id]
        bin_max = bins[bin_id + 1] if bin_id < n_bins else strains.max()
        print(f"{bin_id:4d} | [{bin_min:8.4f}, {bin_max:8.4f}] | "
              f"{n_bin:6d} | {len(train_idx):6d} | {len(val_idx):6d} | {len(test_idx):6d}")

    print("-" * 70)
    print(f"Total: {len(frames):6d} | {len(train_frames):6d} | "
          f"{len(val_frames):6d} | {len(test_frames):6d}")

    return {
        'train': train_frames,
        'valid': val_frames,
        'test': test_frames
    }


def main():
    parser = argparse.ArgumentParser(
        description='División K-Fold estratificada por strain para dataset GaAs MACE.'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='all_data_GaAs.xyz',
        help='Archivo .xyz de entrada (default: all_data_GaAs.xyz)'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.7,
        help='Proporción entrenamiento (default: 0.7)'
    )
    parser.add_argument(
        '--val-ratio',
        type=float,
        default=0.15,
        help='Proporción validación (default: 0.15)'
    )
    parser.add_argument(
        '--test-ratio',
        type=float,
        default=0.15,
        help='Proporción prueba (default: 0.15)'
    )
    parser.add_argument(
        '--bins',
        type=int,
        default=5,
        help='Número de bins para estratificar (default: 5)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=123,
        help='Semilla aleatoria (default: 123)'
    )
    args = parser.parse_args()

    print("=" * 60)
    print("SCRIPT 2: K-FOLD CROSS-VALIDATION ESTRATIFICADA")
    print("=" * 60)

    # Validar proporciones
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if not np.isclose(total_ratio, 1.0):
        print(f"[ERROR] Proporciones suman {total_ratio:.3f}, deben sumar 1.0")
        sys.exit(1)

    # Cargar datos
    frames, strains, config_types = load_structures(args.input)

    # Crear split estratificado
    splits = create_stratified_split(
        frames,
        strains,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        n_bins=args.bins,
        seed=args.seed
    )

    # Guardar splits en el mismo directorio del archivo de entrada
    input_dir = Path(args.input).parent
    outputs = {
        input_dir / 'train_GaAs.xyz': splits['train'],
        input_dir / 'valid_GaAs.xyz': splits['valid'],
        input_dir / 'test_GaAs.xyz': splits['test']
    }

    print("\n[INFO] Guardando archivos:")
    for filepath, structs in outputs.items():
        write(filepath, structs, format='extxyz')
        print(f"  ✓ {filepath}: {len(structs)} configuraciones")

    print("\n" + "=" * 60)
    print("COMPLETADO.")
    print("=" * 60)
    print("\nLos archivos están listos para entrenar MACE:")
    input_dir = Path(args.input).parent
    print(f"  mace-run-train --train_file {input_dir}/train_GaAs.xyz --valid_file {input_dir}/valid_GaAs.xyz ...")


if __name__ == '__main__':
    main()
