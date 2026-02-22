# Changelog

## Migración a Preprocessed-Only Pipeline (2026-02-22)

Limpieza completa del proyecto tras migrar a un pipeline basado exclusivamente en datos preprocesados (`.npy`). Se eliminó todo código muerto relacionado con lectura de `.tif` en runtime, SAR, pretraining mono-temporal (SEN12MS-CR), y utilidades obsoletas.

### Archivos eliminados

| Archivo | Razón |
|---------|-------|
| `standalone_dataloader.py` | Demo del pipeline viejo (.tif) |
| `debug_paths.py` | Script de debug temporal |
| `test_sentinel_download.py` | Test de Sentinel Hub, no parte del pipeline |
| `model/ensemble_reconstruct.py` | No importado por nadie, rutas hardcodeadas |
| `util/pre_compute_data_samples.py` | Computaba coverage desde .tif, reemplazado por `preprocess_to_npy.py` |
| `util/hdf5converter/` | Convertidor HDF5 obsoleto (directorio completo) |
| `environment.yaml` | Reemplazado por venv + `requirements.txt` |
| `model/.gitignore` | Redundante, consolidado en root `.gitignore` |

### `data/dataLoader.py` — limpieza profunda

- **Clase `SEN12MSCR` eliminada** — ya no hay pretraining mono-temporal
- **Imports pesados movidos a scope local**: `tifffile` (dentro de `read_img`), `scipy.ndimage.gaussian_filter` (dentro de `get_cloud_map`), eliminados del top-level: `s2cloudless`, `rasterio`
- **Funciones eliminadas**: `read_tif()`, `process_SAR()`, `get_pairedS1()`, `iterdict()`, `mosaic_patches()`
- **Constructor `SEN12MSCRTS.__init__` simplificado** — eliminados parámetros: `use_sar`, `preprocessed`, `cloud_masks`, `rescale_method`, `custom_samples`
- **`get_paths()` simplificado** — hardcodeado `.npy`, eliminadas ramas SAR
- **`_get_imgs_preprocessed()` renombrado a `get_imgs()`** — eliminada la versión original que leía `.tif`
- **`__getitem__()` simplificado** — eliminados: path de custom_samples, referencias SAR, llamadas a `process_MS` en runtime
- **`sampler()` limpiado** — eliminadas líneas SAR

### `model/parse_args.py` — flags eliminados

- `--use_sar` — SAR ya no soportado
- `--pretrain` — no hay pretraining
- `--vary_samples` — eliminado
- `--root3` — era path a SEN12MS-CR (pretraining)
- `--preprocessed` — ahora siempre es preprocessed
- `--use_custom` — custom samples eliminados

Se mantuvieron: `--min_cov`, `--max_cov` (usados por el sampler).

### `model/train_reconstruct.py`

- Eliminado import de `SEN12MSCR`
- Eliminada `prepare_data_mono()`, fusionada `prepare_data_multi()` en `prepare_data()`
- Eliminadas ramas SAR en logging (`log_train`, `iterate`)
- `import_from_path()` reemplazada por `get_import_data_path()` (más simple)
- Construcción de datasets simplificada: sin pretrain, sin SAR, sin flag preprocessed
- Eliminado bloque de re-seeding de `vary_samples`
- Eliminados bloques de configuración de pretrain

### `model/test_reconstruct.py`

- Eliminados imports de `SEN12MSCR`, `get_pairedS1`
- Eliminado bloque de custom samples y definición de `targ_s2`
- Eliminada rama pretrain
- Construcción de dataset simplificada
- Usa `get_import_data_path` en lugar de `import_from_path`

### `model/src/model_utils.py`

- Eliminada constante `S1_BANDS = 2`
- Todas las instancias de `S1_BANDS*config.use_sar+S2_BANDS` reemplazadas por `S2_BANDS`
- Eliminada rama pretrain en UTAE (fallback a UNet mono-temporal)
- `is_mono=config.pretrain` cambiado a `is_mono=False`

### `.gitignore` — reescrito

Reemplazado el `.gitignore` root (3 líneas rotas) por uno completo con reglas para: datos, Python, venvs, IDEs, testing, Jupyter, OS, y directorios del proyecto. `model/.gitignore` eliminado (redundante).

### `requirements.txt` — actualizado

- **Eliminados**: `pandas`, `geopandas` (no importados), `protobuf` (dep transitiva)
- **Agregado**: `scipy` (usado por `util/detect_cloudshadow.py`)
- **Mantenidos**: `rasterio`, `tifffile`, `s2cloudless` (necesarios para `preprocess_to_npy.py`)

### Entorno

- Creado `.venv/` con `python3 -m venv`
- Todas las dependencias instaladas correctamente

### Verificación

Todos los checks pasaron:
- `python -m py_compile` en cada `.py` modificado
- `from data.dataLoader import SEN12MSCRTS` — OK
- `from data.preprocess_to_npy import process_single_tif` — OK
- `parse_args` dry run — OK
- `import torch; import numpy` — OK
