# Comando: Data Augmentation para GaAs

Genera configuraciones de entrenamiento para MACE a partir de una celda unitaria de GaAs zincblenda, aplicando deformaciones de volumen y desplazamientos atómicos aleatorios (rattle).

## Uso

```bash
kilo data-augmentation [opciones]
```

## Opciones

| Opción | Tipo | Predeterminado | Descripción |
|--------|------|----------------|-------------|
| `--a` | float | 5.650 | Parámetro de red GaAs en Å |
| `--supercell` | string | "2,2,2" | Tamaño de supercelda como "nx,ny,nz" |
| `--n-rattle` | int | 10 | Número de configuraciones rattle por volumen |
| `--n-volume` | int | 5 | Número de puntos de volumen (±2%) |
| `--output` | string | "augmented_GaAs.xyz" | Archivo .xyz de salida |
| `--seed` | int | 42 | Semilla aleatoria para reproducibilidad |

## Ejemplo

```bash
# Generar 100 configuraciones (5 volúmenes × 20 rattles)
kilo data-augmentation --n-rattle 20 --n-volume 5 --output GaAs_training_set.xyz
```

## Output

- Archivo `.xyz` en formato extendido (extxyz) con campos `energy` y `forces` por átomo, compatible con MACE-Torch.

## Nota Importante

⚠️ **El script usa valores dummy (0.0) para energía y fuerzas**. Debes editar la función `generate_configurations()` en `1_data_preparation.py` para inyectar tus resultados DFT reales antes de entrenar.

## Dependencias

- `ase`
- `numpy`

## Script Subyacente

`1_data_preparation.py`
