#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  4 17:21:18 2026

@author: daniel
"""

from ase.io import read, write
import numpy as np

input_xyz = "all_data_GaAs.xyz"

frames = read(input_xyz, index=":")

rng = np.random.default_rng(seed=123)
indices = np.arange(len(frames))
rng.shuffle(indices)

n_total = len(frames)
n_test = 2
n_valid = 2
n_train = n_total - n_valid - n_test

train_indices = indices[:n_train]
valid_indices = indices[n_train:n_train + n_valid]
test_indices = indices[n_train + n_valid:]

train_frames = [frames[i] for i in train_indices]
valid_frames = [frames[i] for i in valid_indices]
test_frames = [frames[i] for i in test_indices]

write("train_GaAs.xyz", train_frames, format="extxyz")
write("valid_GaAs.xyz", valid_frames, format="extxyz")
write("test_GaAs.xyz", test_frames, format="extxyz")

print("Total:", n_total)
print("Train:", len(train_frames))
print("Valid:", len(valid_frames))
print("Test:", len(test_frames))

print("\nÍndices train:", train_indices)
print("Índices valid:", valid_indices)
print("Índices test:", test_indices)