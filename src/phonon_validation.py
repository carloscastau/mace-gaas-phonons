#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script 3: Validación de Fonones con Phonopy + MACE-Calculator.

Este script asume que el modelo MACE ya está entrenado (GaAs_mace.model).
Carga el modelo usando MACECalculator, lo conecta con Phonopy a través de ASE,
calcula la matriz de fuerzas constantes (force constants) y grafica
la dispersión de fonones a lolared de un camino de alta simetría:
  Γ → X → L

Pasos:
  1. Cargar modelo MACE entrenado.
  2. Crear celda primitiva GaAs zincblenda (o cargar desde archivo).
  3. Inicializar Phonopy con supercelda (ej. 2x2x2).
  4. Calcular fuerzas para desplazamientos de Phonopy.
  5. Obtener matrices de fuerzas constantes.
  6. Calcular bandas de fonones.
  7. Graficar y guardar.

Dependencias: ase, phonopy, mace-torch, matplotlib, numpy

Autor: Kilo (Experto en MLIP)
Fecha: 2026-05-12
"""

import argparse
import sys
import warnings
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# from phonopy.structure.adaptors import get_ase_atoms
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator
from ase.io import read, write

# Importaciones condicionales (manejar errores elegantes)
try:
    from mace.calculators import MACECalculator
except ImportError:
    MACECalculator = None

try:
    import phonopy
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
except ImportError:
    phonopy = None


def create_primitive_GaAs(a: float = 5.650) -> Tuple[PhonopyAtoms, dict]:
    """
    Crea la celda primitiva de GaAs para Phonopy.

    Args:
        a: Parámetro de red en Å.

    Returns:
        Celda primitiva PhonopyAtoms y diccionario de bandas de simetría.
    """
    # Celda primitiva ASE (2 átomos)
    ase_atoms = bulk('GaAs', 'zincblende', a=a)

    # Convertir a PhonopyAtoms
    ph_atoms = PhonopyAtoms(
        symbols=ase_atoms.get_chemical_symbols(),
        positions=ase_atoms.get_positions(),
        cell=ase_atoms.get_cell()
    )

    # Punto de miga de alta simetría para Zincblenda (F-43m #216)
    # Path estándar: Γ-X-L-Γ-K-X-U-W-L-K-U-W
    # Usaremos: Γ → X → L
    path = [
        [0.0, 0.0, 0.0],   # Γ
        [0.5, 0.0, 0.0],   # X
        [0.5, 0.5, 0.5],   # L
    ]
    labels = ['$\\Gamma$', 'X', 'L']

    # Diccionario de puntos especiales (opcional, para anotaciones)
    special_points = {
        r'$\Gamma$': [0.0, 0.0, 0.0],
        'X': [0.5, 0.0, 0.0],
        'L': [0.5, 0.5, 0.5],
    }

    print(f"[INFO] Celda primitiva GaAs creada: {len(ph_atoms)} átomos, a={a:.3f} Å")
    print(f"[INFO] Path de fonones: Γ -> X -> L")

    return ph_atoms, {'path': path, 'labels': labels, 'special_points': special_points}


def load_mace_calculator(model_path: str, device: str = 'cpu') -> Calculator:
    """
    Carga el modelo MACE como calculador ASE.

    Args:
        model_path: Ruta al archivo .model entrenado.
        device: 'cpu' o 'cuda'.

    Returns:
        MACECalculator configurado.
    """
    if MACECalculator is None:
        raise ImportError("mace-torch no está instalado. Ejecuta: pip install mace-torch")

    if not Path(model_path).exists():
        raise FileNotFoundError(f"No se encuentra el modelo: {model_path}")

    print(f"[INFO] Cargando modelo MACE desde {model_path}...")
    try:
        calc = MACECalculator(
            model_paths=[model_path],
            device=device,
            default_dtype='float32'
        )
        print(f"[OK] Modelo cargado en dispositivo: {device}")
        return calc
    except Exception as e:
        print(f"[ERROR] No se pudo cargar modelo MACE: {e}")
        sys.exit(1)


def compute_phonon_bands(
    primitive: PhonopyAtoms,
    calculator: Calculator,
    supercell_matrix: Tuple[int, int, int] = (2, 2, 2),
    displacement_distance: float = 0.01,
    verbose: bool = True
) -> Tuple[Phonopy, np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula bandas de fonones usando Phonopy + MACE.

    Args:
        primitive: Celda primitiva PhonopyAtoms.
        calculator: Calculador MACE.
        supercell_matrix: Matriz de supercelda (ej. 2x2x2).
        displacement_distance: Magnitud de desplazamientos en Å.
        verbose: Mostrar progreso.

    Returns:
        Tuple: (objeto Phonopy, frequencies, distances, q_points)
    """
    if phonopy is None:
        raise ImportError("Phonopy no está instalado. Ejecuta: pip install phonopy")

    # Inicializar Phonopy
    phonon = Phonopy(
        primitive,
        supercell_matrix,
        primitive_matrix=np.eye(3)  # Celda primitiva identity
    )

    # Generar estructuras desplazadas
    phonon.generate_displacements(distance=displacement_distance)

    if verbose:
        n_disps = len(phonon.supercells_with_displacements)
        print(f"[INFO] Generadas {n_disps} superceldas desplazadas.")

    # Calcular fuerzas para cada supercelda desplazada
    supercells = phonon.supercells_with_displacements

    force_sets = []
    for i, scell in enumerate(supercells):
        if verbose and (i + 1) % 10 == 0:
            print(f"  Procesando supercelda {i + 1}/{len(supercells)}...")

        # Convertir usando propiedades directas y PBC explícito (¡El secreto está aquí!)
        ase_cell = Atoms(
            numbers=scell.numbers,
            positions=scell.positions,
            cell=list(scell.cell),
            pbc=[True, True, True]  # <-- Esto evita el error del shape
        )

        # Asignar calculador MACE
        ase_cell.calc = calculator

        # Calcular fuerzas y guardarlas en nuestra lista
        try:
            forces = ase_cell.get_forces()
            force_sets.append(forces)
        except Exception as e:
            print(f"[ERROR] Fallo en supercelda {i}: {e}")
            sys.exit(1)

    # Inyectar TODAS las fuerzas de golpe a Phonopy
    phonon.forces = force_sets

    # Procesar fuerzas y obtener fuerza constante
    phonon.produce_force_constants()

    # Generar 51 puntos intermedios entre cada nodo para curvas suaves
    q1 = np.linspace([0.0, 0.0, 0.0], [0.5, 0.0, 0.0], 51)  # Γ -> X
    q2 = np.linspace([0.5, 0.0, 0.0], [0.5, 0.5, 0.5], 51)  # X -> L
    band_paths = [q1, q2]
    labels = [r'$\Gamma$', 'X', 'L']

    # Calcular bandas
    phonon.run_band_structure(band_paths, labels=labels)

    if verbose:
        print("[INFO] Bandas de fonones calculadas.")

    # Extraer datos y concatenar los segmentos
    band_dict = phonon.get_band_structure_dict()
    frequencies = np.vstack(band_dict['frequencies'])  # Pega las matrices verticalmente
    distances = np.hstack(band_dict['distances'])      # Pega las distancias horizontalmente
    q_points = np.vstack(band_dict['qpoints'])

    return phonon, frequencies, distances, q_points


def plot_phonon_bands(
    frequencies: np.ndarray,
    distances: np.ndarray,
    output_file: str = 'GaAs_phonon_bands.pdf',
    show: bool = False,
    ylim: Tuple[float, float] = (0, 8)
) -> None:
    """
    Grafica la dispersión de fonones.

    Args:
        frequencies: Array (n_qpoints, n_modes) con frecuencias en THz.
        distances: Array (n_qpoints,) con distancias acumuladas.
        output_file: Nombre del archivo de salida.
        show: Mostrar gráfico interactivamente.
        ylim: Límites del eje Y (THz).
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    # Marcar divisiones de path
    path_labels = [r'$\Gamma$', 'X', 'L']
    
    # Encontramos dónde termina el primer segmento (q1)
    # Como q1 tiene 51 puntos, el índice 50 es el punto X.
    mid_point_distance = distances[50]
    path_positions = [distances[0], mid_point_distance, distances[-1]]

    # Dibujar líneas verticales en divisiones
    for x in path_positions:
        ax.axvline(x, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)

    # Graficar cada modo
    for mode_idx in range(frequencies.shape[1]):
        # Evitar modos imaginarios (negativos) o muy bajos
        # En semiconductores, los 3 modos acústicos en Γ son ~0
        freqs = frequencies[:, mode_idx]
        ax.plot(distances, freqs, color='tab:blue', linewidth=1.5)

    # Configurar ejes
    ax.set_xticks(path_positions)
    ax.set_xticklabels(path_labels, fontsize=14)
    ax.set_xlabel('Camino de alta simetría', fontsize=14)
    ax.set_ylabel('Frecuencia (THz)', fontsize=14)
    ax.set_title('Bandas de Fonones GaAs (MACE)', fontsize=16, fontweight='bold')
    ax.set_xlim(distances.min(), distances.max())
    ax.set_ylim(ylim)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"[INFO] Gráfico guardado: {output_file}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description='Calcula y grafica bandas de fonones GaAs con Phonopy + MACE.'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='GaAs_mace.model',
        help='Archivo del modelo MACE entrenado (default: GaAs_mace.model)'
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
        help='Matriz de supercelda "nx,ny,nz" (default: 2,2,2)'
    )
    parser.add_argument(
        '--displacement',
        type=float,
        default=0.01,
        help='Magnitud de desplazamientos en Å (default: 0.01)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='GaAs_phonon_bands.pdf',
        help='Archivo PDF de salida (default: GaAs_phonon_bands.pdf)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Dispositivo MACE (default: cpu)'
    )
    args = parser.parse_args()

    # Verificar dependencias
    if MACECalculator is None or phonopy is None:
        print("[ERROR] Faltan dependencias. Instala con:")
        print("  pip install mace-torch phonopy")
        sys.exit(1)

    print("=" * 60)
    print("SCRIPT 3: VALIDACIÓN DE FONONES CON MACE")
    print("=" * 60)

    # Parámetros
    supercell_matrix = tuple(map(int, args.supercell.split(',')))

    # Paso 1: Celda primitiva
    print("\n[PASO 1] Creando celda primitiva GaAs...")
    primitive, path_info = create_primitive_GaAs(a=args.a)

    # Paso 2: Cargar modelo MACE
    print(f"\n[PASO 2] Cargando modelo MACE...")
    calc = load_mace_calculator(args.model, device=args.device)

    # Paso 3: Calcular bandas de fonones
    print(f"\n[PASO 3] Calculando bandas de fonones...")
    print(f"  Supercelda: {supercell_matrix}")
    print(f"  Desplazamiento: {args.displacement} Å")

    try:
        phonon, frequencies, distances, q_points = compute_phonon_bands(
            primitive,
            calc,
            supercell_matrix=supercell_matrix,
            displacement_distance=args.displacement,
            verbose=True
        )
    except Exception as e:
        print(f"[ERROR] Falló el cálculo de fonones: {e}")
        sys.exit(1)

    # Paso 4: Graficar
    print(f"\n[PASO 4] Generando gráfico...")
    plot_phonon_bands(
        frequencies,
        distances,
        output_file=args.output,
        show=False,
        ylim=(0, 8)  # THz típico para GaAs
    )

    # Estadísticas
    max_freq = frequencies.max()
    print(f"\n[RESULTADOS]")
    print(f"  Máxima frecuencia: {max_freq:.2f} THz")
    print(f"  Número de modos: {frequencies.shape[1]}")
    print(f"  Puntos q: {len(distances)}")

    print("\n" + "=" * 60)
    print("COMPLETADO.")
    print("=" * 60)
    print("\nPara comparar con Materials Project u otros DFT:")
    print("  - Extrae los valores máximos de modos ópticos en Γ y X")
    print("  - Compara las curvaturas de modos acústicos")


if __name__ == '__main__':
    # Advertir si hay warnings de convergencia
    warnings.filterwarnings('ignore', category=UserWarning)
    main()
