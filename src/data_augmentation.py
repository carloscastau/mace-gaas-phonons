#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 1: Preparación de Datos con Data Augmentation para GaAs Zincblenda.

Este script toma una celda unitaria de GaAs ( zincblenda ), crea una supercelda,
y genera múltiples configuraciones aplicando:
  - Desplazamientos atómicos aleatorios (Rattle) entre 0.01 y 0.05 Å
  - Deformaciones de volumen simétricas de ±2%

El resultado es un archivo .xyz extendido (extxyz) compatible con MACE-Torch,
con columnas de energía y fuerzas por átomo.

NOTA: En un flujo de trabajo real, las energías y fuerzas vendrían de cálculos DFT.
Este script actualmente usa valores dummy (0.0). Marca claramente dónde debes
 inyectar tus resultados DFT.

Autor: Kilo (Experto en MLIP)
Fecha: 2026-05-12
"""

import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.geometry import Cell
from ase.io import write
from ase.neighborlist import NeighborList


def create_zincblende_GaAs(a: float = 5.650) -> Atoms:
    """
    Crea la celda unitaria de GaAs en estructura zincblenda.

    Args:
        a: Parámetro de red en Ångstroms. Valor típico GaAs: ~5.650 Å.

    Returns:
        Objeto ASE Atoms con la celda unitaria de GaAs.
    """
    try:
        # Usar el constructor de ASE para zincblenda
        atoms = bulk('GaAs', 'zincblende', a=a)
        print(f"[INFO] Celda unitaria GaAs creada. a={a:.3f} Å "
              f"({len(atoms)} átomos)")
        return atoms
    except Exception as e:
        print(f"[ERROR] No se pudo crear la celda GaAs: {e}")
        sys.exit(1)


def create_supercell(atoms: Atoms, multiplier: Tuple[int, int, int]) -> Atoms:
    """
    Crea una supercelda replicando la celda unitaria.

    Args:
        atoms: Celda unitaria ASE Atoms.
        multiplier: Tupla (nx, ny, nz) de réplicas.

    Returns:
        Supercelda ASE Atoms.
    """
    try:
        supercell = atoms * multiplier
        print(f"[INFO] Supercelda {multiplier} creada: {len(supercell)} átomos")
        return supercell
    except Exception as e:
        print(f"[ERROR] No se pudo crear supercelda: {e}")
        sys.exit(1)


def apply_rattle(atoms: Atoms, seed: Optional[int] = None) -> Atoms:
    """
    Aplica desplazamientos aleatorios (rattle) a los átomos.

    Args:
        atoms: Estructura ASE Atoms.
        seed: Semilla para reproducibilidad (None aleatorio).

    Returns:
        Estructura con átomos desplazados.
    """
    rng = np.random.default_rng(seed)
    n_atoms = len(atoms)

    # Desplazamiento aleatorio uniforme entre -0.05 y 0.05 Å
    displacement = rng.uniform(-0.05, 0.05, size=(n_atoms, 3))

    # Aplicar desplazamientos
    atoms.set_positions(atoms.get_positions() + displacement)

    return atoms


def apply_volume_deformation(atoms: Atoms, strain_percent: float) -> Atoms:
    """
    Aplica deformación de volumen simétrica (estado plano de deformación).

    Args:
        atoms: Estructura ASE Atoms.
        strain_percent: Porcentaje de deformación (±2% = 0.02).

    Returns:
        Estructura deformada.
    """
    # Factor de escala lineal: V' = V*(1+ε)^3 => a' = a * (1+ε)^(1/3)
    scale = (1.0 + strain_percent) ** (1/3)

    # Obtener celda y escalar
    cell = atoms.get_cell()
    atoms.set_cell(cell * scale, scale_atoms=True)

    return atoms


def generate_configurations(
    base_atoms: Atoms,
    n_rattle: int = 10,
    n_volume: int = 3,
    rattle_seed: Optional[int] = 42
) -> List[Atoms]:
    """
    Genera conjunto de configuraciones con diferentes deformaciones.

    Estrategia:
      - Volúmenes: evenly spaced entre -2% y +2%
      - Para cada volumen: n_rattle configuraciones con rattle diferente

    Args:
        base_atoms: Estructura base sin deformar.
        n_rattle: Número de desplazamientos aleatorios por volumen.
        n_volume: Número de puntos de volumen.
        rattle_seed: Semilla base para generación aleatoria.

    Returns:
        Lista de estructuras ASE Atoms generadas.
    """
    configs = []

    # Rango de deformaciones: -2% a +2%
    strains = np.linspace(-0.02, 0.02, n_volume)

    for i, strain in enumerate(strains):
        for j in range(n_rattle):
            # Copiar estructura base
            atoms = base_atoms.copy()

            # Aplicar deformación de volumen
            atoms = apply_volume_deformation(atoms, strain)

            # Aplicar rattle (con semilla única por config)
            seed = rattle_seed + i * 1000 + j if rattle_seed else None
            atoms = apply_rattle(atoms, seed=seed)

            # IMPORTANTE: AQUÍ DEBES INYECTAR LA ENERGÍA Y FUERZAS REALES
            # desde tu cálculo DFT. Por ahora usamos valores dummy.
            # Ejemplo:
            #   atoms.info['energy'] = dft_energy  # en eV
            #   atoms.set_array('forces', dft_forces)  # shape (n_atoms, 3) en eV/Å

            atoms.info['energy'] = 0.0  # ⚠️ REEMPLAZAR con valor DFT
            atoms.set_array('forces', np.zeros((len(atoms), 3)))  # ⚠️ REEMPLAZAR

            # Añadir metadata útil
            atoms.info['config_type'] = 'augmented'
            atoms.info['strain'] = strain
            atoms.info['rattle_id'] = j

            configs.append(atoms)

    print(f"[INFO] Generadas {len(configs)} configuraciones "
          f"({n_volume} volúmenes × {n_rattle} rattles)")

    return configs


def main():
    parser = argparse.ArgumentParser(
        description='Genera configuraciones GaAs con data augmentation para MACE.'
    )
    parser.add_argument(
        '--a',
        type=float,
        default=5.650,
        help='Parámetro de red GaAs en Å (default: 5.650)'
    )
    parser.add_argument(
        '--supercell',
        type=str,
        default='2,2,2',
        help='Tamaño supercelda "nx,ny,nz" (default: 2,2,2)'
    )
    parser.add_argument(
        '--n-rattle',
        type=int,
        default=10,
        help='Número de rattles por volumen (default: 10)'
    )
    parser.add_argument(
        '--n-volume',
        type=int,
        default=5,
        help='Número de puntos de volumen (default: 5)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='augmented_GaAs.xyz',
        help='Archivo .xyz de salida (default: augmented_GaAs.xyz)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Semilla aleatoria (default: 42)'
    )
    args = parser.parse_args()

    print("=" * 60)
    print("SCRIPT 1: DATA AUGMENTATION PARA GaAs")
    print("=" * 60)

    # Paso 1: Crear celda unitaria
    print("\n[PASO 1] Creando celda unitaria GaAs zincblenda...")
    supercell_mult = tuple(map(int, args.supercell.split(',')))
    unit_cell = create_zincblende_GaAs(a=args.a)
    supercell = create_supercell(unit_cell, supercell_mult)

    # Paso 2: Generar configuraciones
    print(f"\n[PASO 2] Generando configuraciones...")
    print(f"  - Rattle por volumen: {args.n_rattle}")
    print(f"  - Puntos de volumen: {args.n_volume}")
    print(f"  - Deformación: ±2%")
    configs = generate_configurations(
        supercell,
        n_rattle=args.n_rattle,
        n_volume=args.n_volume,
        rattle_seed=args.seed
    )

    # Paso 3: Guardar en formato extxyz
    print(f"\n[PASO 3] Guardando en {args.output}...")
    try:
        write(args.output, configs, format='extxyz')
        print(f"[OK] Archivo guardado: {Path(args.output).absolute()}")
        print(f"[INFO] Total configuraciones: {len(configs)}")
    except Exception as e:
        print(f"[ERROR] No se pudo guardar {args.output}: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("COMPLETADO.")
    print("=" * 60)
    print("\n⚠️  RECUERDA: Reemplaza los valores dummy de energía/fuerzas")
    print("   con tus resultados DFT antes de entrenar MACE.")
    print("   Edita la función generate_configurations() en este script.")


if __name__ == '__main__':
    main()
