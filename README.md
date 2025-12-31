# Agricultural Field Detection and Area Calculation System

A comprehensive Python-based system for detecting agricultural fields from satellite imagery and calculating their areas using computer vision and geospatial analysis techniques.

## Features

- **Satellite Image Acquisition**: Download high-resolution satellite imagery from various sources
- **Image Preprocessing**: Cloud masking, normalization, and enhancement
- **NDVI Calculation**: Automated vegetation index computation using NIR and RED bands  
- **Field Detection**: Contour-based field boundary detection using OpenCV
- **Area Calculation**: Geodesic area calculations with coordinate system transformations
- **Interactive Visualization**: Web-based maps with Folium and static analysis plots
- **Multiple Output Formats**: GeoPackage, JSON summaries, and interactive HTML maps

## Technology Stack

- **Python 3.8+**
- **OpenCV** - Image processing and contour detection
- **Rasterio** - Geospatial raster data handling
- **GeoPandas/Shapely** - Geometric operations and area calculations
- **Matplotlib** - Static visualizations
- **Folium** - Interactive web maps
- **NumPy/SciPy** - Numerical computations
- **Scikit-image** - Advanced image processing

## Installation

1. **Clone the repository:**
```bash
cd "e:\\CV GEO\\agricultural_field_detection"
```

2. **Install required packages:**
```bash
pip install -r requirements.txt
```

### Required Packages
```
opencv-python==4.9.0.80
rasterio==1.3.10
geopandas==0.14.4
shapely==2.0.4
matplotlib==3.8.4
folium==0.16.0
numpy==1.26.4
sentinelsat==1.2.1
requests==2.31.0
Pillow==10.3.0
scikit-image==0.22.0
pyproj==3.6.1
xarray==2024.3.0
netcdf4==1.6.5
```

## Quick Start

### Demo Analysis
Run the demonstration with predefined agricultural regions:
```bash
python main.py --demo
```

### Custom Region Analysis
Analyze a specific area using bounding box coordinates:
```bash
python main.py --bbox -121.0,36.0,-120.0,37.0 --region "my_farm"
```

### Full Parameter Example
```bash
python main.py \\
  --bbox -94.0,41.0,-93.0,42.0 \\
  --region "iowa_corn_fields" \\
  --output "results" \\
  --ndvi-threshold 0.3 \\
  --min-field-area 1000 \\
  --max-field-area 50000
```

## System Architecture

### 1. Image Acquisition (`src/image_acquisition.py`)
- Downloads Sentinel-2 imagery (synthetic for demo)
- Supports multiple data sources:
  - Sentinel Hub API
  - Microsoft Planetary Computer
  - USGS Earth Explorer
  - Google Earth Engine

### 2. Image Preprocessing (`src/image_preprocessing.py`)
- **Cloud Masking**: Removes cloud-covered pixels
- **Normalization**: Percentile-based or histogram equalization
- **Enhancement**: Adaptive histogram equalization for vegetation contrast
- **Validation**: Orthorectification and CRS verification

### 3. NDVI Calculation & Field Detection (`src/ndvi_field_detection.py`)
- **NDVI Formula**: `(NIR - RED) / (NIR + RED)`
- **Vegetation Segmentation**: Threshold-based binary masking
- **Contour Detection**: OpenCV-based boundary identification
- **Morphological Operations**: Noise reduction and shape refinement

### 4. Area Calculation (`src/area_calculation.py`)
- **Coordinate Transformation**: Pixel to geographic coordinates
- **Geodesic Area**: Earth curvature-aware calculations using UTM projections
- **Multiple Units**: Square meters, hectares, and acres
- **Export Formats**: GeoPackage, JSON summaries

### 5. Visualization (`src/visualization.py`)
- **Interactive Maps**: Folium-based web maps with multiple layers
- **Static Analysis**: Matplotlib plots and charts
- **Overlay Support**: Satellite imagery, NDVI, and field boundaries
- **Statistics Panels**: Real-time area and field count displays

## Output Files

### Generated Outputs
- `{region}_processed.tif` - Preprocessed satellite image
- `{region}_area_summary.json` - Area calculations and statistics
- `{region}_fields.gpkg` - GeoPackage with field polygons
- `{region}_fields_map.html` - Interactive web map
- `{region}_analysis.png` - Static analysis visualization
- `{region}_area_comparison.png` - Field size comparison charts

### Example Output Structure
```
output/
├── california_central_valley_processed.tif
├── california_central_valley_area_summary.json
├── california_central_valley_fields.gpkg
├── california_central_valley_fields_map.html
├── california_central_valley_analysis.png
├── california_central_valley_area_comparison.png
└── all_regions_summary.json
```

## NDVI Calculation Details

The Normalized Difference Vegetation Index (NDVI) is calculated using:

```
NDVI = (NIR - RED) / (NIR + RED)
```

**NDVI Value Interpretation:**
- **-1 to 0**: Water bodies, built areas, bare soil
- **0 to 0.3**: Sparse vegetation, stressed crops
- **0.3 to 0.6**: Moderate vegetation, healthy crops
- **0.6 to 1.0**: Dense vegetation, very healthy crops

## Area Calculation Methods

### 1. Simple Pixel Method
```python
area_m² = pixel_count × (pixel_size_meters)²
```

### 2. Geodesic Method (Recommended)
- Converts to appropriate UTM projection
- Accounts for Earth's curvature
- Higher accuracy for large fields

**Example for 10m resolution Sentinel-2:**
- Field with 2000 pixels = 2000 × 100 = 200,000 m² = 20 hectares

## Sample Agricultural Regions

The system includes predefined test regions:

| Region | Coordinates | Description |
|--------|-------------|-------------|
| California Central Valley | (-121.0, 36.0, -120.0, 37.0) | Large-scale agriculture |
| Iowa Farmland | (-94.0, 41.0, -93.0, 42.0) | Corn and soybean fields |
| France Agricultural | (2.0, 48.0, 3.0, 49.0) | European farming region |
| Argentina Pampas | (-61.0, -35.0, -60.0, -34.0) | South American agriculture |

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ndvi_threshold` | 0.3 | Minimum NDVI for vegetation detection |
| `min_field_area` | 1000 | Minimum field size (pixels) |
| `max_field_area` | 100000 | Maximum field size (pixels) |
| `cloud_threshold` | 0.3 | Cloud detection sensitivity |
| `smoothing_sigma` | 0.5 | Gaussian smoothing parameter |

## API Integration

### Sentinel Hub API Setup
```python
# Add your Sentinel Hub credentials
SENTINEL_HUB_CLIENT_ID = "your_client_id"
SENTINEL_HUB_CLIENT_SECRET = "your_client_secret"
```

### Microsoft Planetary Computer
```python
# Install additional packages for Planetary Computer
pip install planetary-computer pystac-client
```

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Memory Issues with Large Images**
   - Reduce image resolution
   - Process smaller tiles
   - Increase system memory

3. **Coordinate System Errors**
   - Verify bounding box format: `min_lon,min_lat,max_lon,max_lat`
   - Ensure coordinates are in WGS84 (EPSG:4326)

4. **No Fields Detected**
   - Lower NDVI threshold (try 0.2)
   - Adjust min/max field area parameters
   - Check image quality and cloud coverage

## Performance Optimization

### For Large Areas
- Process in tiles/chunks
- Use cloud-optimized GeoTIFF (COG)
- Implement parallel processing

### Memory Management
- Use rasterio windowed reading
- Process bands separately
- Clear variables after use

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Create Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Sentinel-2** for high-quality satellite imagery
- **OpenCV** for computer vision capabilities
- **GDAL/Rasterio** for geospatial data processing
- **Folium** for interactive mapping

## Contact

For questions or support, please open an issue on the GitHub repository.

---

**Note**: This system currently uses synthetic satellite data for demonstration. For production use, integrate with real satellite data sources like Sentinel Hub, Google Earth Engine, or Microsoft Planetary Computer.# Agricultural-Field-Detection-Area-Estimation-from-Satellite-Imagery-
