#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  4 17:50:50 2026

@author: daniel
"""

import numpy as np
import matplotlib.pyplot as plt

from ase.build import bulk, make_supercell
from mace.calculators import MACECalculator


# 1. Modelo MACE entrenado
model_path = "checkpoints/GaAs_r2scan_test_run-123.model"

calc = MACECalculator(
    model_paths=model_path,
    device="cpu",
    default_dtype="float64",
)


# 2. Parámetros de red a evaluar
# a_values = np.array([
#     5.55,
#     5.60,
#     5.65104970,
#     5.70,
#     5.75,
#     5.80,
#     5.85,
#     5.90,
# ])
a0 = 5.65104970
delta_a = 0.01

n_back = 10
n_fwd = 20

a_values = a0 + np.arange(-n_back, n_fwd + 1) * delta_a

# 3. Matriz para construir supercelda 2x2x2
P = np.array([
    [2, 0, 0],
    [0, 2, 0],
    [0, 0, 2],
])


# 4. Calcular energía y fuerzas con MACE
results = []

for a in a_values:
    atoms_prim = bulk("GaAs", crystalstructure="zincblende", a=a)
    atoms = make_supercell(atoms_prim, P)

    atoms.calc = calc

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    e_per_atom = energy / len(atoms)
    fmax = np.abs(forces).max()

    results.append([a, energy, e_per_atom, fmax])

    print(f"a = {a:.8f} Å")
    print(f"  E total  = {energy:.10f} eV")
    print(f"  E/atom   = {e_per_atom:.10f} eV/atom")
    print(f"  fmax     = {fmax:.6e} eV/Å")


# 5. Guardar archivo .dat
results = np.array(results)

np.savetxt(
    "Ea_MACE_GaAs.dat",
    results,
    header="a_A E_total_eV E_per_atom_eV fmax_eV_per_A",
    fmt="%.10f"
)

print("\nArchivo generado: Ea_MACE_GaAs.dat")


# 6. Preparar datos para graficar
a = results[:, 0]
E_total = results[:, 1]
E_per_atom = results[:, 2]
fmax = results[:, 3]

E_rel = E_per_atom - np.min(E_per_atom)


# 7. Graficar energía relativa
plt.figure()
plt.plot(a, E_rel * 1000, "o-", linewidth=1.5, markersize=6)

plt.xlabel("Parámetro de red $a$ (Å)")
plt.ylabel("$E - E_{min}$ (meV/átomo)")
plt.title("Curva $E(a)$ de GaAs con MACE")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("Ea_MACE_GaAs.png", dpi=300)
plt.savefig("Ea_MACE_GaAs.pdf")

plt.show()


# 8. Graficar fuerza máxima
plt.figure()
plt.plot(a, fmax, "o-", linewidth=1.5, markersize=6)

plt.xlabel("Parámetro de red $a$ (Å)")
plt.ylabel("$F_{max}$ (eV/Å)")
plt.title("Fuerza máxima de GaAs con MACE")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("Fmax_MACE_GaAs.png", dpi=300)
plt.savefig("Fmax_MACE_GaAs.pdf")

plt.show()

print("\nGráficas generadas:")
print("Ea_MACE_GaAs.png")
print("Ea_MACE_GaAs.pdf")
print("Fmax_MACE_GaAs.png")
print("Fmax_MACE_GaAs.pdf")