#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  4 14:22:53 2026

@author: daniel

Calcula fuerzas con MACE para las superceldas generadas por phonopy
y escribe un FORCE_SETS compatible con el flujo Quantum ESPRESSO/phonopy.

Importante:
- MACE/ASE entrega fuerzas en eV/Angstrom.
- Para el FORCE_SETS del flujo QE/phonopy, convertimos fuerzas a Ry/bohr.
"""

import shutil
from pathlib import Path

import yaml
import numpy as np

from ase.io import read
from mace.calculators import MACECalculator


# 1. Carpeta de phonopy
folder = Path("fonones_a_5.65104970/test")


# 2. Modelo MACE entrenado
model_path = "checkpoints/GaAs_r2scan_test_run-123.model"


# 3. Archivo FORCE_SETS que generaremos
force_sets_file = folder / "FORCE_SETS_MACE"


# 4. Si True, resta la fuerza promedio para quitar drift numérico
subtract_drift = True


# 5. Conversión de unidades
# MACE/ASE: eV/Angstrom
# QE/phonopy: Ry/bohr
ry_to_ev = 13.605693122994
bohr_to_ang = 0.529177210903

evA_to_rybohr = bohr_to_ang / ry_to_ev


# 6. Cargar calculadora MACE
calc = MACECalculator(
    model_paths=model_path,
    device="cpu",
    default_dtype="float64",
)


def read_displacements_from_phonopy_yaml(yaml_file):
    with open(yaml_file, "r") as f:
        data = yaml.safe_load(f)

    displacements = []

    if "displacements" in data:
        raw_displacements = data["displacements"]

        for entry in raw_displacements:
            atom_number = entry.get("atom", None)
            displacement = entry.get("displacement", None)

            if atom_number is None:
                atom_number = entry.get("number", None)

            if atom_number is None or displacement is None:
                raise RuntimeError(
                    "No pude leer atom/displacement en phonopy_disp.yaml"
                )

            displacements.append(
                (int(atom_number), np.array(displacement, dtype=float))
            )

    elif "first_atoms" in data:
        raw_displacements = data["first_atoms"]

        for entry in raw_displacements:
            atom_number = entry.get("number", None)
            displacement = entry.get("displacement", None)

            if atom_number is None or displacement is None:
                raise RuntimeError(
                    "No pude leer number/displacement en phonopy_disp.yaml"
                )

            displacements.append(
                (int(atom_number), np.array(displacement, dtype=float))
            )

    else:
        raise RuntimeError(
            "No encontré displacements ni first_atoms en phonopy_disp.yaml"
        )

    atom_numbers = [x[0] for x in displacements]

    # FORCE_SETS usa numeración de átomos desde 1.
    # Si el YAML viniera desde 0, lo convertimos.
    if min(atom_numbers) == 0:
        displacements = [
            (atom_number + 1, disp)
            for atom_number, disp in displacements
        ]

    return displacements


def read_supercell_with_fallback(sc_file):
    try:
        atoms = read(sc_file, format="espresso-in")
        return atoms

    except Exception:
        merged_file = sc_file.with_name(sc_file.stem + "-merged.in")

        if merged_file.exists():
            atoms = read(merged_file, format="espresso-in")
            return atoms

        raise RuntimeError(
            f"No pude leer {sc_file} ni encontré {merged_file}"
        )


# 7. Revisar archivos necesarios
phonopy_yaml = folder / "phonopy_disp.yaml"

if not phonopy_yaml.exists():
    raise FileNotFoundError(f"No encontré {phonopy_yaml}")

if not Path(model_path).exists():
    raise FileNotFoundError(f"No encontré el modelo MACE: {model_path}")


# 8. Leer desplazamientos desde phonopy_disp.yaml
displacements = read_displacements_from_phonopy_yaml(phonopy_yaml)


# 9. Buscar superceldas generadas por phonopy
supercell_files = sorted(folder.glob("supercell-*.in"))

supercell_files = [
    f for f in supercell_files
    if "-merged" not in f.stem
]

if len(supercell_files) == 0:
    raise FileNotFoundError(f"No encontré supercell-*.in en {folder}")

if len(supercell_files) != len(displacements):
    raise RuntimeError(
        "El número de superceldas no coincide con el número de desplazamientos:\n"
        f"superceldas = {len(supercell_files)}\n"
        f"desplazamientos = {len(displacements)}"
    )


# 10. Calcular fuerzas con MACE
all_forces_qe_units = []
nat = None

print("Calculando fuerzas con MACE...\n")
print("Carpeta:", folder)
print("Modelo:", model_path)
print("Conversión usada:")
print(f"1 eV/Angstrom = {evA_to_rybohr:.12f} Ry/bohr\n")

for sc_file in supercell_files:
    atoms = read_supercell_with_fallback(sc_file)

    if nat is None:
        nat = len(atoms)

    if len(atoms) != nat:
        raise RuntimeError(f"Número de átomos inconsistente en {sc_file}")

    atoms.calc = calc

    # Fuerzas originales de MACE/ASE en eV/Angstrom
    forces_evA = atoms.get_forces()

    if subtract_drift:
        drift_evA = forces_evA.mean(axis=0)
        forces_evA = forces_evA - drift_evA

    # Fuerzas convertidas para FORCE_SETS en flujo QE/phonopy
    forces_rybohr = forces_evA * evA_to_rybohr

    all_forces_qe_units.append(forces_rybohr)

    # Guardamos también las fuerzas legibles en eV/Angstrom
    force_out_evA = folder / f"{sc_file.stem}_MACE_forces_eV_A.dat"

    np.savetxt(
        force_out_evA,
        forces_evA,
        header="Fx_eV_per_A Fy_eV_per_A Fz_eV_per_A",
        fmt="% .12f"
    )

    # Y las fuerzas convertidas en Ry/bohr
    force_out_rybohr = folder / f"{sc_file.stem}_MACE_forces_Ry_bohr.dat"

    np.savetxt(
        force_out_rybohr,
        forces_rybohr,
        header="Fx_Ry_per_bohr Fy_Ry_per_bohr Fz_Ry_per_bohr",
        fmt="% .12f"
    )

    print(sc_file.name)
    print(f"  nat = {len(atoms)}")
    print(f"  fmax = {np.abs(forces_evA).max():.8f} eV/Angstrom")
    print(f"  fmax = {np.abs(forces_rybohr).max():.8e} Ry/bohr")
    print(f"  fuerzas eV/A guardadas en {force_out_evA.name}")
    print(f"  fuerzas Ry/bohr guardadas en {force_out_rybohr.name}\n")


# 11. Escribir FORCE_SETS_MACE
with open(force_sets_file, "w") as f:
    f.write(f"{nat}\n")
    f.write(f"{len(displacements)}\n\n")

    for (atom_number, displacement), forces_rybohr in zip(
        displacements,
        all_forces_qe_units
    ):
        f.write(f"{atom_number}\n")

        f.write(
            f"{displacement[0]: .16f} "
            f"{displacement[1]: .16f} "
            f"{displacement[2]: .16f}\n"
        )

        for force in forces_rybohr:
            f.write(
                f"{force[0]: .16f} "
                f"{force[1]: .16f} "
                f"{force[2]: .16f}\n"
            )

        f.write("\n")


print("Archivo generado:")
print(force_sets_file)


# 12. Respaldar FORCE_SETS viejo y copiar el nuevo como FORCE_SETS
force_sets_default = folder / "FORCE_SETS"

if force_sets_default.exists():
    backup = folder / "FORCE_SETS_backup"
    shutil.copy2(force_sets_default, backup)

    print("\nYa existía FORCE_SETS.")
    print("Hice respaldo en:")
    print(backup)

shutil.copy2(force_sets_file, force_sets_default)

print("\nFORCE_SETS_MACE como:")
print(force_sets_default)


# 13. Aviso final
print("\nListo.")
print("Ahora puedes entrar a la carpeta y generar las constantes de fuerza:")
print(f"cd {folder}")
print("phonopy-load phonopy_disp.yaml --writefc")