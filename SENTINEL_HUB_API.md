# Sentinel Hub API - Informe Completo

## 1. Instancia del Proyecto

- **Instance ID:** `f95281b1-0997-4556-816c-5ab5442f3c4a`
- **Tipo de autenticacion:** WMS/OGC (via `instance_id`). OAuth (client_id/secret) esta expirado.
- **Coleccion en uso:** Sentinel-2 L2A (`sentinel-2-l2a`)
- **Libreria:** `sentinelhub==3.11.4` (compatible con Python 3.12)

---

## 2. Capas Configuradas en la Instancia (WMS)

Estas son las layers configuradas en el dashboard de Sentinel Hub para esta instancia. Se consultaron via `GetCapabilities`:

| Layer | Tipo | Descripcion |
|-------|------|-------------|
| `TRUE-COLOR` | Visual | RGB (B04, B03, B02) - imagen en color real |
| `NDVI` | Visual | Indice de vegetacion coloreado |
| `GNDVI` | Visual | Indice de vegetacion verde coloreado |
| `NDWI` | Visual | Indice de agua coloreado |
| `MSAVI2` | Visual | Indice de vegetacion modificado coloreado |
| `NDRE` | Visual | Indice de borde rojo coloreado |
| `BAND-8` | Visual | Banda 8 (NIR) directa |
| `NDVI-INDEX` | Indice raw | NDVI como float32 (valores -1 a 1) |
| `GNDVI-INDEX` | Indice raw | GNDVI como float32 |
| `NDWI-INDEX` | Indice raw | NDWI como float32 |
| `MSAVI2-INDEX` | Indice raw | MSAVI2 como float32 |
| `NDRE-INDEX` | Indice raw | NDRE como float32 |

**Total: 12 layers** (6 visuales + 5 indices raw + 1 banda directa)

> **Nota:** `BAND-8` no se usa actualmente en el proyecto. Las layers visuales devuelven imagenes RGBA (uint8), los indices devuelven valores float32 de un solo canal.

---

## 3. Coordenadas / Cobertura Geografica

### Sentinel-2 cubre practicamente todo el mundo

No hay restriccion de coordenadas. Sentinel-2 tiene cobertura global terrestre entre **84°N y 56°S**. Se puede descargar cualquier area dentro de esa franja.

### Como saber si hay datos para una zona y fecha especifica

Con `WmsRequest` simplemente se hace la consulta y se verifica si devuelve datos:

```python
from sentinelhub import WmsRequest, DataCollection, MimeType, CRS, BBox

request = WmsRequest(
    data_collection=DataCollection.SENTINEL2_L2A,
    layer='TRUE-COLOR',
    bbox=BBox([lon_min, lat_min, lon_max, lat_max], crs=CRS.WGS84),
    time=('2025-01-01', '2025-01-31'),
    width=512,
    maxcc=0.3,
    image_format=MimeType.TIFF,
    config=config,
)

# Ver fechas disponibles SIN descargar las imagenes
dates = request.get_dates()
print(f"Imagenes disponibles: {len(dates)}")
for d in dates:
    print(f"  {d}")
```

### Frecuencia de revisita

- **Sentinel-2:** cada **5 dias** (2 satelites: S2A + S2B)
- **Sentinel-1 (radar):** cada **6-12 dias**
- **Landsat 8/9:** cada **8 dias** (combinados)

---

## 4. Bandas de Sentinel-2 L2A

Las 12 bandas espectrales disponibles:

| Banda | Nombre | Longitud de onda (nm) | Resolucion (m) | Uso principal |
|-------|--------|----------------------|----------------|---------------|
| B01 | Coastal Aerosol | 443 | 60 | Deteccion de aerosoles |
| B02 | Blue | 490 | 10 | Color real, agua |
| B03 | Green | 560 | 10 | Color real, vegetacion |
| B04 | Red | 665 | 10 | Color real, vegetacion |
| B05 | Red Edge 1 | 705 | 20 | Vegetacion, stress |
| B06 | Red Edge 2 | 740 | 20 | Vegetacion, stress |
| B07 | Red Edge 3 | 783 | 20 | Vegetacion, LAI |
| B08 | NIR | 842 | 10 | Vegetacion, biomasa |
| B8A | NIR Narrow | 865 | 20 | Vegetacion, vapor de agua |
| B09 | Water Vapour | 945 | 60 | Vapor de agua atmosferico |
| B11 | SWIR 1 | 1610 | 20 | Nieve, humedad suelo |
| B12 | SWIR 2 | 2190 | 20 | Geologia, humedad suelo |

> **Nota:** La banda B10 (Cirrus, 1375nm) no esta disponible en L2A (solo en L1C) porque se usa internamente para la correccion atmosferica.

### Metabandas disponibles

| Metabanda | Descripcion |
|-----------|-------------|
| `SCL` | Scene Classification Layer (vegetacion, agua, nubes, sombras, etc.) |
| `CLD` | Probabilidad de nubes (%) |
| `CLM` | Mascara de nubes (binaria) |
| `CLP` | Probabilidad de nubes (continua) |
| `SNW` | Probabilidad de nieve (%) |
| `AOT` | Espesor optico de aerosoles |
| `dataMask` | Mascara de datos validos |
| `sunAzimuthAngles` | Angulo azimutal del sol |
| `sunZenithAngles` | Angulo cenital del sol |
| `viewAzimuthMean` | Angulo azimutal medio de observacion |
| `viewZenithMean` | Angulo cenital medio de observacion |

---

## 5. Indices de Vegetacion (formulas)

Los que usa el proyecto actualmente:

| Indice | Formula | Bandas | Uso |
|--------|---------|--------|-----|
| NDVI | (B08 - B04) / (B08 + B04) | NIR, Red | Salud de vegetacion general |
| GNDVI | (B08 - B03) / (B08 + B03) | NIR, Green | Contenido de clorofila |
| NDWI | (B03 - B08) / (B03 + B08) | Green, NIR | Contenido de agua |
| MSAVI2 | (2*B08+1 - sqrt((2*B08+1)^2 - 8*(B08-B04))) / 2 | NIR, Red | Vegetacion en suelo expuesto |
| NDRE | (B08 - B05) / (B08 + B05) | NIR, Red Edge 1 | Stress y contenido de nitrogeno |

### Indices adicionales que se podrian agregar

| Indice | Formula | Bandas | Uso |
|--------|---------|--------|-----|
| EVI | 2.5 * (B08-B04) / (B08 + 6*B04 - 7.5*B02 + 1) | NIR, Red, Blue | Vegetacion densa (mejor que NDVI en zonas tropicales) |
| SAVI | ((B08-B04) / (B08+B04+L)) * (1+L), L=0.5 | NIR, Red | Similar a NDVI pero corrige por suelo |
| NDMI | (B08 - B11) / (B08 + B11) | NIR, SWIR1 | Contenido de humedad en vegetacion |
| NBR | (B08 - B12) / (B08 + B12) | NIR, SWIR2 | Deteccion de areas quemadas |
| CRI | (1/B02) - (1/B03) | Blue, Green | Contenido de carotenoides |
| LAI | Via evalscript complejo | Multiples | Indice de area foliar |
| ARVI | (B08 - (2*B04 - B02)) / (B08 + (2*B04 - B02)) | NIR, Red, Blue | NDVI resistente a atmosfera |

---

## 6. Otras Colecciones Disponibles

Se pueden usar con `DataCollection` sin cambiar de instancia:

### Sentinel-1 (Radar SAR)
- **Bandas:** VV, VH (polarizaciones)
- **Resolucion:** 10m
- **Ventaja:** Funciona con nubes (radar)
- **Uso:** Humedad del suelo, inundaciones, estructura de cultivos
- **Revisita:** 6-12 dias

### Sentinel-3 OLCI
- **Bandas:** 21 bandas (400-1020nm)
- **Resolucion:** 300m
- **Uso:** Monitoreo de oceanos, calidad de agua, vegetacion a gran escala

### Sentinel-5P
- **Bandas:** CO, NO2, O3, SO2, CH4, HCHO, aerosoles, nubes
- **Resolucion:** 5.5km x 3.5km
- **Uso:** Calidad del aire, gases atmosfericos

### Landsat 8/9 (OT L1 y L2)
- **Bandas L2:** 8 bandas + termal
- **Resolucion:** 30m (15m pancromatico)
- **Uso:** Complementar Sentinel-2 con historico desde 1984

### MODIS
- **Bandas:** 7 bandas
- **Resolucion:** 250-1000m
- **Uso:** Monitoreo diario a gran escala

### DEM Copernicus 30m
- **Banda:** DEM (elevacion)
- **Resolucion:** 30m
- **Uso:** Modelo de elevacion digital, pendientes, orientacion

### Harmonized Landsat-Sentinel (HLS)
- **Bandas:** 15 bandas armonizadas
- **Resolucion:** 30m
- **Uso:** Serie temporal continua combinando Landsat y Sentinel

---

## 7. Capacidades de la API

### Lo que se puede hacer con WMS (lo que usa el proyecto)

| Capacidad | Soporte | Notas |
|-----------|---------|-------|
| Descargar imagenes por BBox | Si | Cualquier rectangulo de coordenadas |
| Filtrar por fecha | Si | Rango o fecha exacta |
| Filtrar por nubosidad | Si | Parametro `maxcc` (0-1) |
| Consultar fechas disponibles | Si | `request.get_dates()` |
| Guardar automaticamente | Si | `save_data=True` |
| Formatos de salida | Si | TIFF, PNG, JPEG |
| Multiples resoluciones | Si | Parametro `width` o `resolution` |

### Lo que se podria hacer con Process API (requiere OAuth valido)

| Capacidad | Descripcion |
|-----------|-------------|
| Evalscripts personalizados | Escribir JavaScript para procesamiento en el servidor |
| Multiples outputs | Descargar varias capas en un solo request |
| Tipos de dato | Elegir UINT8, INT16, FLOAT32 |
| Mosaicking | Combinar multiples pasadas (mas reciente, menos nubes, etc.) |
| Geometrias arbitrarias | Usar poligonos en vez de solo rectangulos |
| Batch Processing | Procesar areas grandes en batch |
| Statistical API | Obtener estadisticas sin descargar imagenes |
| Catalog API | Buscar imagenes disponibles con filtros avanzados |
| Async Processing | Procesar en background y recibir notificacion |

### Para usar Process API

Las credenciales OAuth actuales (`SH_ID_CLIENT`/`SH_SECRET`) estan expiradas. Para renovarlas:

1. Ir a https://apps.sentinel-hub.com/dashboard/
2. User Settings > OAuth Clients
3. Crear nuevo client (copiar ID y Secret)
4. Actualizar en `sentinel_hub.py:49-50`

---

## 8. Limitaciones de la Cuenta

### Cuotas tipicas (dependen del plan)

| Recurso | Free Trial | Explorer | Enterprise |
|---------|-----------|----------|------------|
| Processing Units/mes | 30,000 | 100,000+ | Custom |
| Requests/min | 50 | 500 | Custom |
| Tamano max imagen | 2500x2500 px | 2500x2500 px | Configurable |
| Instancias | 1 | Multiples | Multiples |

> Las cuotas exactas dependen del plan contratado. Se pueden verificar en el dashboard.

---

## 9. Ejemplo Rapido: Consultar fechas disponibles para cualquier zona

```python
from sentinelhub import SHConfig, WmsRequest, MimeType, CRS, BBox, DataCollection

config = SHConfig()
config.instance_id = 'f95281b1-0997-4556-816c-5ab5442f3c4a'

# Definir coordenadas de interes [lon_min, lat_min, lon_max, lat_max]
bbox = BBox([-83.95, 9.84, -83.92, 9.87], crs=CRS.WGS84)

request = WmsRequest(
    data_collection=DataCollection.SENTINEL2_L2A,
    layer='TRUE-COLOR',
    bbox=bbox,
    time=('2025-01-01', '2025-12-31'),
    width=64,  # resolucion baja para consulta rapida
    maxcc=0.3,
    image_format=MimeType.TIFF,
    config=config,
)

# Solo consultar fechas (no descarga imagenes)
dates = request.get_dates()
print(f"{len(dates)} imagenes disponibles:")
for d in dates:
    print(f"  {d.strftime('%Y-%m-%d %H:%M')}")
```

---

## Fuentes

- [Sentinel Hub - Sentinel-2 L2A Documentation](https://docs.sentinel-hub.com/api/latest/data/sentinel-2-l2a/)
- [Sentinel-2 Bands - GIS Geography](https://gisgeography.com/sentinel-2-bands-combinations/)
- [sentinelhub-py GitHub](https://github.com/sentinel-hub/sentinelhub-py)
- [Sentinel-2 Bands - ClearSKY Knowledge](https://clearsky.vision/knowledge/sentinel2-spectral-bands)
- Datos obtenidos directamente de la API WMS GetCapabilities de la instancia del proyecto
