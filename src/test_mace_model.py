#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  4 17:41:59 2026

@author: daniel
"""

import numpy as np

from ase.io import read
from mace.calculators import MACECalculator


model_path = "checkpoints/GaAs_r2scan_test_run-123.model"

frames = read("test_GaAs.xyz", index=":")

calc = MACECalculator(
    model_paths=model_path,
    device="cpu",
    default_dtype="float64",
)

for i, atoms in enumerate(frames):
    ref_energy = atoms.get_potential_energy()
    ref_forces = atoms.get_forces()

    atoms_mlip = atoms.copy()
    atoms_mlip.calc = calc

    pred_energy = atoms_mlip.get_potential_energy()
    pred_forces = atoms_mlip.get_forces()

    dE_per_atom = (pred_energy - ref_energy) / len(atoms)

    force_error = pred_forces - ref_forces
    mae_force = np.mean(np.abs(force_error))
    max_force_error = np.max(np.abs(force_error))

    print(f"\nConfig {i}")
    print(f"E_DFT      = {ref_energy:.10f} eV")
    print(f"E_MLIP     = {pred_energy:.10f} eV")
    print(f"dE/atom    = {dE_per_atom * 1000:.6f} meV/atom")
    print(f"MAE forces = {mae_force * 1000:.6f} meV/Angstrom")
    print(f"Max error  = {max_force_error * 1000:.6f} meV/Angstrom")