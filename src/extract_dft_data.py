#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  4 16:42:06 2026

@author: daniel

Convierte salidas de Quantum ESPRESSO en carpetas fonones_a_*
a un archivo all_data.xyz para MLIP.
"""

from pathlib import Path

import numpy as np

from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator


root_dir = Path(".")
compound = "GaAs"

output_xyz = Path("all_data_GaAs.xyz")

patterns = [
    "fonones_a_*/*merged.out",
]

out_files = []

for pattern in patterns:
    out_files.extend(root_dir.glob(pattern))

out_files = sorted(set(out_files))

print(f"Archivos .out encontrados inicialmente: {len(out_files)}")

frames = []
failed = []
skipped = []

for out_file in out_files:
    text = out_file.read_text(errors="ignore")

    if "JOB DONE" not in text:
        skipped.append((out_file, "No tiene JOB DONE"))
        continue

    try:
        atoms = read(out_file, format="espresso-out", index=-1)

        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()

        try:
            stress = atoms.get_stress()
        except Exception:
            stress = None

        if stress is None:
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=energy,
                forces=forces,
            )
        else:
            atoms.calc = SinglePointCalculator(
                atoms,
                energy=energy,
                forces=forces,
                stress=stress,
            )

        atoms.info["config_type"] = "phonopy_volume"
        atoms.info["source_file"] = str(out_file)

        volume_folder = out_file.parent.name
        atoms.info["volume_label"] = volume_folder

        frames.append(atoms)

        fmax = np.abs(forces).max()
        print(f"OK: {out_file} | nat={len(atoms)} | E={energy:.8f} eV | fmax={fmax:.6f} eV/A")

    except Exception as err:
        failed.append((out_file, str(err)))


if len(frames) == 0:
    raise RuntimeError("No se pudo leer ninguna salida válida de QE.")

write(output_xyz, frames, format="extxyz")

print("\nResumen:")
print(f"Configuraciones escritas: {len(frames)}")
print(f"Archivo generado: {output_xyz.resolve()}")

if skipped:
    print("\nArchivos omitidos:")
    for f, reason in skipped:
        print(f"{f} | {reason}")

if failed:
    print("\nArchivos que fallaron al leer:")
    for f, reason in failed:
        print(f"{f} | {reason}")