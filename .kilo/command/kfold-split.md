# Comando: K-Fold Split Estratificado para GaAs

Divide un archivo .xyz grande en conjuntos de entrenamiento, validación y prueba, de forma estratificada por el grado de deformación (strain). Esto asegura que cada split sea representativo del espacio de configuraciones completo.

## Uso

```bash
kilo kfold-split [opciones]
```

## Opciones

| Opción | Tipo | Predeterminado | Descripción |
|--------|------|----------------|-------------|
| `--input` | string | "all_data_GaAs.xyz" | Archivo .xyz de entrada |
| `--train-ratio` | float | 0.70 | Proporción para entrenamiento |
| `--val-ratio` | float | 0.15 | Proporción para validación |
| `--test-ratio` | float | 0.15 | Proporción para prueba |
| `--bins` | int | 5 | Número de bins para estratificar por strain |
| `--seed` | int | 123 | Semilla aleatoria |

## Ejemplo

```bash
# División 80/10/10 estratificada en 10 bins
kilo kfold-split --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1 --bins 10
```

## Output

 Tres archivos:
  - `train_GaAs.xyz`
  - `valid_GaAs.xyz`
  - `test_GaAs.xyz`

## Metodología

1. Lee todas las estructuras y extrae el `strain` de los metadatos (campo `info['strain']`).
2. Discretiza el rango de strain en `n_bins` intervalos.
3. Para cada bin, divide proporcionalmente en los tres conjuntos con shuffle interno.
4. Guarda los archivos en formato extxyz.

## Script Subyacente

`2_kfold_split.py`
