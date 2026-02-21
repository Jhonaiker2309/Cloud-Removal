"""
Script standalone para probar la descarga de imagenes de Sentinel Hub.
Usa WmsRequest (API OGC/WMS) con las credenciales del proyecto,
igual que en sentinel_hub.py.
No requiere Django, base de datos ni AWS.

Uso:
    .venv/bin/python test_sentinel_download.py
"""

import os
import shutil
import numpy as np
from sentinelhub import SHConfig, WmsRequest, MimeType, CRS, BBox, DataCollection

# --- Credenciales del proyecto (de sentinel_hub.py:48-50) ---
SH_INSTANCE = 'f95281b1-0997-4556-816c-5ab5442f3c4a'
SH_ID_CLIENT = '2a8c7a36-590a-4566-b905-c88c04fd4814'
SH_SECRET = 'b^1DQ)L*5-u:/^7Uxy3.M:1<Ny/a<hErBt3,#0C*'

# --- Configuracion ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "sentinel_test_images")
TEMP_DIR = "/tmp/sentinel_test_raw"
# BBox: zona agricola en el Valle Central de Costa Rica (Cartago)
BBOX_COORDS = [-83.95, 9.84, -83.92, 9.87]
DATE_RANGE = ("2025-12-01", "2025-12-31")
CLOUD_COVERAGE = 0.3

# Capas del proyecto (de sentinel_hub.py search_images + search_index)
VISUAL_LAYERS = ["TRUE-COLOR", "NDVI", "GNDVI", "NDWI", "MSAVI2", "NDRE"]
INDEX_LAYERS = ["NDVI-INDEX", "GNDVI-INDEX", "NDWI-INDEX", "MSAVI2-INDEX", "NDRE-INDEX"]
ALL_LAYERS = VISUAL_LAYERS + INDEX_LAYERS


def get_config():
    """Configura SHConfig igual que en sentinel_hub.py:61-67."""
    key = SHConfig()
    key.instance_id = SH_INSTANCE
    key.sh_client_id = SH_ID_CLIENT
    key.sh_client_secret = SH_SECRET
    return key


def print_image_info(image_array):
    print(f"    Shape: {image_array.shape}, Dtype: {image_array.dtype}")
    print(f"    Min: {image_array.min()}, Max: {image_array.max()}, Mean: {image_array.mean():.2f}")
    non_zero = np.count_nonzero(image_array)
    total = image_array.size
    print(f"    Pixeles con datos: {non_zero}/{total} ({100*non_zero/total:.1f}%)")


def download_layer(layer_name, config, bbox):
    """Descarga una capa usando WmsRequest (igual que sentinel_hub.py:135-145)."""
    request = WmsRequest(
        data_collection=DataCollection.SENTINEL2_L2A,
        layer=layer_name,
        data_folder=TEMP_DIR,
        bbox=bbox,
        time=DATE_RANGE,
        width=512,
        maxcc=CLOUD_COVERAGE,
        image_format=MimeType.TIFF,
        config=config,
    )

    data = request.get_data(save_data=True)
    dates = request.get_dates()
    filenames = request.get_filename_list()

    return data, dates, filenames


def main():
    print("=" * 60)
    print("Test de descarga de imagenes Sentinel Hub (WmsRequest)")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(TEMP_DIR, exist_ok=True)
    print(f"\nDirectorio de salida: {OUTPUT_DIR}")
    print(f"BBox: {BBOX_COORDS}")
    print(f"Fecha: {DATE_RANGE}")
    print(f"Max cloud coverage: {CLOUD_COVERAGE}")
    print(f"Capas a descargar: {len(ALL_LAYERS)}")

    config = get_config()
    bbox = BBox(bbox=BBOX_COORDS, crs=CRS.WGS84)

    # Primero descargamos TRUE-COLOR para obtener las fechas disponibles
    print(f"\n--- Obteniendo fechas disponibles ---")
    tc_data, tc_dates, tc_filenames = download_layer("TRUE-COLOR", config, bbox)
    unique_dates = sorted(set(d.strftime("%Y-%m-%d") for d in tc_dates))
    print(f"  Fechas encontradas: {unique_dates}")

    # Estructura: {fecha: {capa: (image, src_path)}}
    images_by_date = {d: {} for d in unique_dates}

    # Guardar TRUE-COLOR ya descargado
    for image, date, filename in zip(tc_data, tc_dates, tc_filenames):
        date_str = date.strftime("%Y-%m-%d")
        src_path = os.path.join(TEMP_DIR, filename)
        images_by_date[date_str]["TRUE-COLOR"] = (image, src_path)

    # Descargar el resto de las capas
    remaining_layers = [l for l in ALL_LAYERS if l != "TRUE-COLOR"]
    for layer in remaining_layers:
        print(f"  Descargando {layer}...")
        data, dates, filenames = download_layer(layer, config, bbox)
        for image, date, filename in zip(data, dates, filenames):
            date_str = date.strftime("%Y-%m-%d")
            if date_str in images_by_date:
                src_path = os.path.join(TEMP_DIR, filename)
                images_by_date[date_str][layer] = (image, src_path)

    # Guardar con estructura de carpetas por fecha
    print(f"\n--- Guardando imagenes ---")
    for date_str in sorted(images_by_date.keys()):
        layers = images_by_date[date_str]
        date_dir = os.path.join(OUTPUT_DIR, date_str)
        os.makedirs(date_dir, exist_ok=True)
        print(f"\n  {date_str}/ ({len(layers)} capas)")

        for layer_name in ALL_LAYERS:
            if layer_name not in layers:
                continue
            image, src_path = layers[layer_name]
            dest_path = os.path.join(date_dir, f"{layer_name}.tiff")
            shutil.copy2(src_path, dest_path)
            size_kb = os.path.getsize(dest_path) / 1024
            print(f"    {layer_name}.tiff ({size_kb:.1f} KB)")
            print_image_info(image)

    # Limpiar temporales
    shutil.rmtree(TEMP_DIR, ignore_errors=True)

    # Resumen
    print("\n" + "=" * 60)
    print("RESUMEN")
    print("=" * 60)
    print(f"Carpeta: {OUTPUT_DIR}")
    total_files = 0
    for date_dir in sorted(os.listdir(OUTPUT_DIR)):
        date_path = os.path.join(OUTPUT_DIR, date_dir)
        if not os.path.isdir(date_path):
            continue
        files = sorted(os.listdir(date_path))
        total_files += len(files)
        print(f"\n  {date_dir}/ ({len(files)} archivos)")
        for f in files:
            fpath = os.path.join(date_path, f)
            size_kb = os.path.getsize(fpath) / 1024
            print(f"    {f} - {size_kb:.1f} KB")
    print(f"\nTotal: {total_files} archivos en {len(unique_dates)} fechas")
    print()


if __name__ == "__main__":
    main()
