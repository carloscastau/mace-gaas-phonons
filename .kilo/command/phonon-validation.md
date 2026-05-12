# Comando: Validación de Fonones con MACE

Calcula y grafica las bandas de fonones de GaAs usando el modelo MACE entrenado y Phonopy. Conecta MACE-Calculator con Phonopy a través de ASE para obtener la matriz de fuerzas constantes y la dispersión fonónica a lo largo del camino Γ–X–L.

## Uso

```bash
kilo phonon-validation [opciones]
```

## Opciones

| Opción | Tipo | Predeterminado | Descripción |
|--------|------|----------------|-------------|
| `--model` | string | "GaAs_mace.model" | Modelo MACE entrenado |
| `--a` | float | 5.650 | Parámetro de red GaAs en Å |
| `--supercell` | string | "2,2,2" | Matriz de supercelda "nx,ny,nz" |
| `--displacement` | float | 0.01 | Magnitud de desplazamientos en Å |
| `--output` | string | "GaAs_phonon_bands.pdf" | Archivo PDF de salida |
| `--device` | string | "cpu" | Dispositivo ('cpu' o 'cuda') |

## Ejemplo

```bash
# Calcular fonones con modelo entrenado en GPU
kilo phonon-validation --model results/GaAs_trained.model --device cuda
```

## Output

- Archivo PDF con la gráfica de bandas de fonones.
- Información en consola: frecuencias máximas, número de modos.

## Pasos del Cálculo

1. **Celda primitiva**: Construye GaAs zincblenda como PhonopyAtoms.
2. **Carga modelo**: MACECalculator desde el archivo `.model`.
3. **Generación de desplazamientos**: Phonopy crea supercelda + perturbaciones.
4. **Cálculo de fuerzas**: ASE+MACE evalúa cada supercelda desplazada.
5. **Fuerzas constantes**: Phonopy procesa las fuerzas y obtiene `force_constants`.
6. **Bandas**: Calcula eigenfrecuencias a lolared del path Γ–X–L.
7. **Gráfico**: Matplotlib grafica frecuencias vs. distancia recíproca.

## Validación

Compara el gráfico generado con:
- Databases: Materials Project (mp-2531), AFLOW, OQMD.
- Referencia DFT: Valores típicos GaAs modo óptico Γ ≈ 8 THz, X ≈ 7 THz, L ≈ 7 THz.

## Script Subyacente

`3_phonon_validation.py`
