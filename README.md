# Pipeline de Validacion de Fonones GaAs mediante MACE

Este repositorio contiene un flujo de trabajo automatizado para el entrenamiento de Potenciales Interatomicos de Machine Learning (MLIP) utilizando la arquitectura MACE y su posterior validacion mediante el calculo de estructuras de bandas de fonones con Phonopy.

El proyecto sigue la estructura de directorios estandar Cookiecutter y las convenciones de programacion PEP8.

## Estructura del Proyecto

- data/raw/: Datos primarios provenientes de calculos DFT (Quantum Espresso).
- data/processed/: Datasets consolidados en formato .xyz y particiones de entrenamiento.
- src/: Codigo fuente en Python para procesamiento, entrenamiento y validacion.
- models/: Almacenamiento de modelos entrenados y puntos de control (checkpoints).
- results/: Graficas de dispersion de fonones y metricas de error.
- logs/: Registros de salida detallados del proceso de entrenamiento.

## Requisitos del Sistema

Es necesario contar con las siguientes dependencias:
- Python 3.9 o superior
- MACE-torch
- Phonopy
- ASE (Atomic Simulation Environment)
- Matplotlib y Numpy

## Ejecucion del Pipeline

Para ejecutar el flujo completo de forma secuencial, desde la extraccion de datos hasta la generacion de resultados finales, utilice el script de automatizacion adjunto:

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh