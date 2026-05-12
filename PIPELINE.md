# Pipeline MLIP para GaAs con MACE-Torch

Este directorio contiene un pipeline completo para entrenar y validar potenciales de ML para GaAs zincblenda.

## Estructura

```
.
├── 1_data_preparation.py    # Genera datos con augmentation (rattle + strain)
├── 2_kfold_split.py         # Divide .xyz en train/val/test estratificado
├── 3_phonon_validation.py   # Calcula bandas de fonones con MACE+Phonopy
├── .kilo/
│   └── command/
│       ├── data-augmentation.md
│       ├── kfold-split.md
│       └── phonon-validation.md
├── kilo.json                # Configuración Kilo
└── [archivos de datos]      # .xyz, .model, etc.
```

## Flujo de Trabajo

### Paso 1: Data Augmentation

```bash
# Generar 100 configuraciones (5 volúmenes × 20 rattles)
python3 1_data_preparation.py --n-rattle 20 --n-volume 5 --output GaAs_augmented.xyz
```

⚠️ **IMPORTANTE**: Edita `1_data_preparation.py` línea 102-104 para reemplazar:
```python
atoms.info['energy'] = 0.0  # → valor DFT real
atoms.set_array('forces', np.zeros(...))  # → fuerzas DFT reales
```

### Paso 2: División Estratificada

```bash
# Dividir en 70/15/15 estratificado por strain
python3 2_kfold_split.py --input GaAs_augmented.xyz --bins 5
```

Resulta:
- `train_GaAs.xyz` → para entrenar MACE
- `valid_GaAs.xyz` → para validación durante entrenamiento
- `test_GaAs.xyz` → para test final

### Paso 3: Entrenar MACE (externo)

```bash
# Ejemplo (ajusta hiperparámetros)
mace-train train_GaAs.xyz valid_GaAs.xyz --name GaAs_model --epochs 500
```

### Paso 4: Validación de Fonones

```bash
# Calcular bandas con modelo entrenado
python3 3_phonon_validation.py --model GaAs_model.model --output bands.pdf
```

El gráfico `.pdf` compara la dispersión fonónica de MACE contra referencias DFT.

## Comandos Kilo

Con Kilo instalado, también puedes:
```bash
kilo data-augmentation --n-rattle 30 --output full_dataset.xyz
kilo kfold-split --bins 10
kilo phonon-validation --model trained/GaAs.model --device cuda
```

## Requisitos

```bash
pip install ase phonopy mace-torch matplotlib numpy
```

## Notas Técnicas

- **Formato extxyz**: MACE requiere columnas `energy` (atributo) y `forces` (array atómico).
- **Estratificación**: `2_kfold_split.py` agrupa por `info['strain']` para evitar bias.
- **Phonopy**: Usa `distance=0.01 Å` por defecto (ajustable).
- **Path fonónico**: Γ (0,0,0) → X (0.5,0,0) → L (0.5,0.5,0.5) (coordenadas recíprocas).

## Referencias

- MACE-Torch: https://github.com/ACEsuit/mace-torch
- Phonopy: https://phonopy.github.io/phonopy/
- ASE: https://wiki.fysik.dtu.dk/ase/
