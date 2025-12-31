"""
Agricultural Field Detection and Area Calculation System - Main Application

This is the primary entry point for the agricultural field detection system.
It orchestrates the complete pipelin            print(f"\n=== STARTING AGRICULTURAL FIELD DETECTION ===") from            print("\nSTAGE 1: SATELLITE IMAGE ACQUISITION")satellite image acquisition through
field boundary detection to area calculation and visualization.

System Architecture:
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ Image           │───▶│ Image            │───▶│ NDVI            │
│ Acquisition     │    │ Preprocessing    │    │ Calculation     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│ Data Storage    │    │ Field Detection  │◀───│ Area            │
│ & Metadata      │    │ & Boundary       │    │ Calculation     │
└─────────────────┘    │ Extraction       │    └─────────────────┘
                       └──────────────────┘
                                │
                                ▼
                       ┌──────────────────┐
                       │ Visualization    │
                       │ & Results        │
                       └──────────────────┘

Usage Examples:
    # Process default area (California Central Valley)
    python main.py
    
    # Process specific bounding box
    python main.py --bbox "40.7128,-74.0060,40.7589,-73.9441"
    
    # Custom output directory and parameters
    python main.py --output "my_results" --bbox "45.0,-122.0,46.0,-121.0"

Dependencies:
    - All src/ modules (image_acquisition, preprocessing, detection, etc.)
    - Required packages: see requirements.txt
    - Geospatial libraries: rasterio, geopandas, shapely
    - Computer vision: opencv-python, scikit-image
    - Visualization: matplotlib, folium
"""

# Standard library imports for application infrastructure
import argparse          # Command-line argument parsing
import os               # Operating system interface (file operations)
import sys              # System-specific parameters and functions
import traceback        # Exception traceback formatting
import json             # JSON serialization for results storage
from typing import Tuple, Optional, Dict, Any  # Type hints for code clarity

# Add src directory to Python path for module imports
# This allows importing from the src/ subdirectory
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    # Import all core system modules with error handling
    from src.image_acquisition import SatelliteImageDownloader      # Satellite image download/generation
    from src.image_preprocessing import ImagePreprocessor           # Image cleaning and enhancement
    from src.ndvi_field_detection import NDVICalculator, LandCoverClassifier  # NDVI and field detection
    from src.area_calculation import AreaCalculator                 # Geographic area measurements
    from src.visualization import MapVisualizer, create_area_comparison_chart  # Maps and charts
except ImportError as e:
    # Provide helpful error message if imports fail
    print(f"Import error: {e}")
    print("Make sure all required packages are installed:")
    print("   pip install -r requirements.txt")
    print("Verify that all files in src/ directory are present")
    sys.exit(1)

import numpy as np      # Numerical computing library


class AgriculturalFieldDetector:
    """
    Main orchestrator class for the agricultural field detection pipeline.
    
    This class integrates all system components and manages the complete workflow
    from satellite image acquisition through field detection to area calculation
    and visualization. It provides a high-level interface that abstracts the
    complexity of the individual processing steps.
    
    Attributes:
        output_dir (str): Directory for saving all output files
        downloader (SatelliteImageDownloader): Handles image acquisition
        preprocessor (ImagePreprocessor): Manages image preprocessing
        ndvi_calculator (NDVICalculator): Computes NDVI and vegetation analysis
        area_calculator (AreaCalculator): Calculates geographic areas
        visualizer (MapVisualizer): Creates maps and visualizations
    """
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize the agricultural field detector with all required components.
        
        Sets up the complete processing pipeline by instantiating all core modules
        and creating the output directory structure for results storage.
        
        Args:
            output_dir (str): Root directory for saving all output files
                            Default: "output" (creates if doesn't exist)
        """
        # Store output directory and ensure it exists
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)  # Create directory if it doesn't exist
        
        # Initialize all processing components in the correct order
        print("Initializing Agricultural Field Detection System...")
        
        # Image acquisition component - handles satellite data download/generation
        self.downloader = SatelliteImageDownloader()
        print("  Satellite image downloader ready")
        
        # Image preprocessing component - cleans and enhances raw imagery
        self.preprocessor = ImagePreprocessor()
        print("  Image preprocessor ready")
        
        # NDVI calculation component - computes vegetation indices
        self.ndvi_calculator = NDVICalculator()
        print("  NDVI calculator ready")
        
        # Area calculation component - converts pixel measurements to real-world areas
        self.area_calculator = AreaCalculator()
        print("  Area calculator ready")
        
        # Visualization component - creates maps and charts
        self.visualizer = MapVisualizer(output_dir)
        print("  Visualization system ready")
        
        print("Agricultural Field Detector initialized successfully!")
    
    def run_complete_pipeline(self, bbox: Tuple[float, float, float, float],
                            region_name: str = "agricultural_region",
                            ndvi_threshold: float = 0.3,
                            min_field_area: int = 1000,
                            max_field_area: int = 100000) -> Dict[str, Any]:
        """
        Execute the complete agricultural field detection pipeline.
        
        This is the main processing method that coordinates all pipeline stages:
        1. Satellite image acquisition/generation
        2. Image preprocessing and enhancement
        3. NDVI calculation for vegetation analysis
        4. Field boundary detection using computer vision
        5. Geographic area calculation with proper projections
        6. Interactive visualization and results generation
        
        Args:
            bbox: Geographic bounding box as (min_lon, min_lat, max_lon, max_lat)
                  Coordinates in WGS84 decimal degrees
            region_name: Descriptive name for the analysis region (for file naming)
            ndvi_threshold: NDVI threshold for vegetation detection (0.0 to 1.0)
                          Higher values = stricter vegetation requirements
            min_field_area: Minimum field size in pixels (filters small noise)
            max_field_area: Maximum field size in pixels (filters large non-field areas)
            
        Returns:
            Dict[str, Any]: Comprehensive results dictionary containing:
                - region_name: Input region identifier
                - bbox: Input bounding box coordinates
                - parameters: All processing parameters used
                - success: Boolean indicating overall pipeline success
                - error: Error message if pipeline failed
                - outputs: Dictionary of all generated file paths and results
                - statistics: Summary statistics (field count, total area, etc.)
        """
        # Initialize comprehensive results structure
        results = {
            'region_name': region_name,
            'bbox': bbox,
            'parameters': {
                'ndvi_threshold': ndvi_threshold,
                'min_field_area': min_field_area,
                'max_field_area': max_field_area
            },
            'success': False,                    # Will be set to True if pipeline completes
            'error': None,                       # Will contain error message if pipeline fails
            'outputs': {                         # Paths to all generated files
                'image_path': None,
                'processed_image_path': None,
                'field_results': [],
                'map_path': None,
                'summary_path': None
            },
            'statistics': {                      # Summary statistics
                'total_fields': 0,
                'total_area_hectares': 0.0,
                'average_field_size': 0.0,
                'processing_time': 0.0
            }
        }
        
        try:
            # Start timing the entire pipeline for performance metrics
            import time
            start_time = time.time()
            
            print(f"\\n🌾 === STARTING AGRICULTURAL FIELD DETECTION ===")
            print(f"Region: {region_name}")
            print(f"Bounding box: {bbox}")
            print(f"Parameters: NDVI≥{ndvi_threshold}, Area∈[{min_field_area},{max_field_area}] pixels")
            
            # PIPELINE STAGE 1: SATELLITE IMAGE ACQUISITION
            print("\\n🛰️  STAGE 1: SATELLITE IMAGE ACQUISITION")
            print("-" * 50)
            image_path = self.downloader.download_sentinel2_sample(bbox)
            results['outputs']['image_path'] = image_path
            
            # Step 2: Preprocess image
            print("\\n2. PREPROCESSING IMAGE...")
            processed_image, metadata = self.preprocessor.preprocess_pipeline(
                image_path,
                apply_cloud_masking=True,
                normalization_method='percentile',
                enhance_contrast=True,
                apply_smoothing=True
            )
            
            # Save processed image
            processed_image_path = os.path.join(self.output_dir, f"{region_name}_processed.tif")
            self.preprocessor.save_processed_image(processed_image, metadata, processed_image_path)
            results['outputs']['processed_image_path'] = processed_image_path
            
            # Step 3: Calculate NDVI and detect fields
            print("\\n3. CALCULATING NDVI AND DETECTING FIELDS...")
            
            # Extract RGB and NIR bands
            if processed_image.shape[0] >= 4:
                red_band = processed_image[0]
                nir_band = processed_image[3]
            else:
                print("Warning: Not enough bands for NDVI calculation. Using synthetic NIR.")
                red_band = processed_image[0]
                nir_band = processed_image[0] * 2  # Synthetic NIR
            
            # Calculate NDVI
            ndvi = self.ndvi_calculator.calculate_ndvi(red_band, nir_band)
            print(f"NDVI range: {np.nanmin(ndvi):.3f} to {np.nanmax(ndvi):.3f}")
            
            # Detect vegetation and field boundaries
            vegetation_mask = self.ndvi_calculator.threshold_vegetation(ndvi, threshold=ndvi_threshold)
            vegetation_percentage = np.sum(vegetation_mask) / vegetation_mask.size * 100
            print(f"Vegetation covers {vegetation_percentage:.1f}% of the area")
            
            # Detect field contours
            contours = self.ndvi_calculator.detect_field_contours(
                vegetation_mask, 
                min_area=min_field_area,
                max_area=max_field_area
            )
            refined_contours = self.ndvi_calculator.refine_contours(contours)
            print(f"Detected {len(refined_contours)} potential agricultural fields")
            
            # Step 4: Calculate areas
            print("\\n4. CALCULATING FIELD AREAS...")
            if refined_contours:
                field_results = self.area_calculator.calculate_areas_batch(
                    refined_contours,
                    metadata['transform'],
                    method='geodesic'
                )
                
                print(f"Successfully calculated areas for {len(field_results)} fields")
                
                # Print field summary
                total_area_ha = sum(field['area_hectares'] for field in field_results)
                print(f"Total agricultural area: {total_area_ha:.2f} hectares ({total_area_ha * 2.47:.2f} acres)")
                
                results['outputs']['field_results'] = field_results
                
                # Export results
                summary_path = os.path.join(self.output_dir, f"{region_name}_area_summary.json")
                self.area_calculator.export_area_summary(field_results, summary_path)
                results['outputs']['summary_path'] = summary_path
                
                # Create GeoPackage
                gpkg_path = os.path.join(self.output_dir, f"{region_name}_fields.gpkg")
                try:
                    self.area_calculator.create_geopackage(field_results, gpkg_path)
                except Exception as e:
                    print(f"Warning: Could not create GeoPackage: {e}")
                
            else:
                print("No fields detected with the current parameters")
                field_results = []
                results['outputs']['field_results'] = field_results
            
            # Step 5: Create visualizations
            print("\\n5. CREATING VISUALIZATIONS...")
            
            # Create static visualization
            static_viz_path = os.path.join(self.output_dir, f"{region_name}_analysis.png")
            self.visualizer.create_static_visualization(
                processed_image, ndvi, field_results, static_viz_path
            )
            
            # Create area comparison chart if fields were detected
            if field_results:
                chart_path = os.path.join(self.output_dir, f"{region_name}_area_comparison.png")
                create_area_comparison_chart(field_results, chart_path)
            
            # Create interactive map
            try:
                bounds = metadata['bounds']  # (left, bottom, right, top)
                map_bounds = (bounds.bottom, bounds.left, bounds.top, bounds.right)  # (south, west, north, east)
                
                interactive_map = self.visualizer.create_comprehensive_map(
                    processed_image, ndvi, field_results, map_bounds,
                    title=f"Agricultural Fields - {region_name.title()}"
                )
                
                map_path = self.visualizer.save_map(
                    interactive_map, 
                    f"{region_name}_fields_map.html"
                )
                results['outputs']['map_path'] = map_path
                
            except Exception as e:
                print(f"Warning: Could not create interactive map: {e}")
            
            print(f"\\n=== ANALYSIS COMPLETE FOR {region_name.upper()} ===")
            print(f"Results saved to: {self.output_dir}")
            
            results['success'] = True
            return results
            
        except Exception as e:
            error_msg = f"Error in pipeline: {str(e)}"
            print(f"\\nERROR: {error_msg}")
            print(f"Traceback: {traceback.format_exc()}")
            results['error'] = error_msg
            return results
    
    def analyze_multiple_regions(self, regions: Dict[str, Tuple[float, float, float, float]]) -> Dict[str, Dict[str, Any]]:
        """
        Analyze multiple agricultural regions.
        
        Args:
            regions: Dictionary of region_name -> bbox
            
        Returns:
            Dictionary of results for each region
        """
        all_results = {}
        
        for region_name, bbox in regions.items():
            print(f"\\n{'='*60}")
            print(f"ANALYZING REGION: {region_name.upper()}")
            print(f"{'='*60}")
            
            results = self.run_complete_pipeline(bbox, region_name)
            all_results[region_name] = results
            
            if results['success']:
                print(f"{region_name} analysis completed successfully")
            else:
                print(f"{region_name} analysis failed: {results['error']}")
        
        # Save combined results
        combined_results_path = os.path.join(self.output_dir, "all_regions_summary.json")
        with open(combined_results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        print(f"\\nCombined results saved to: {combined_results_path}")
        return all_results


def parse_bbox(bbox_string: str) -> Tuple[float, float, float, float]:
    """Parse bounding box string to tuple."""
    try:
        coords = [float(x.strip()) for x in bbox_string.split(',')]
        if len(coords) != 4:
            raise ValueError("Bounding box must have 4 coordinates")
        return tuple(coords)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid bounding box format: {e}")


def main():
    """Main function to run the agricultural field detection system."""
    parser = argparse.ArgumentParser(
        description="Agricultural Field Detection and Area Calculation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze California Central Valley
  python main.py --bbox -121.0,36.0,-120.0,37.0 --region "california_central_valley"
  
  # Analyze Iowa farmland
  python main.py --bbox -94.0,41.0,-93.0,42.0 --region "iowa_farmland"
  
  # Run demo with predefined regions
  python main.py --demo
        """
    )
    
    parser.add_argument(
        '--bbox',
        type=parse_bbox,
        help='Bounding box as min_lon,min_lat,max_lon,max_lat'
    )
    
    parser.add_argument(
        '--region',
        type=str,
        default='agricultural_region',
        help='Name for the region being analyzed'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--ndvi-threshold',
        type=float,
        default=0.3,
        help='NDVI threshold for vegetation detection (default: 0.3)'
    )
    
    parser.add_argument(
        '--min-field-area',
        type=int,
        default=1000,
        help='Minimum field area in pixels (default: 1000)'
    )
    
    parser.add_argument(
        '--max-field-area',
        type=int,
        default=100000,
        help='Maximum field area in pixels (default: 100000)'
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run demo analysis on predefined agricultural regions'
    )
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = AgriculturalFieldDetector(args.output)
    
    if args.demo:
        # Run demo with predefined regions
        print("Running demonstration analysis on predefined agricultural regions...")
        
        demo_regions = {
            "california_central_valley": (-121.0, 36.0, -120.0, 37.0),
            "iowa_farmland": (-94.0, 41.0, -93.0, 42.0),
            "france_agricultural": (2.0, 48.0, 3.0, 49.0)
        }
        
        results = detector.analyze_multiple_regions(demo_regions)
        
        # Print summary
        print("\\n" + "="*60)
        print("DEMO ANALYSIS SUMMARY")
        print("="*60)
        
        for region_name, result in results.items():
            if result['success']:
                field_count = len(result['outputs']['field_results'])
                total_area = sum(field['area_hectares'] for field in result['outputs']['field_results'])
                print(f"{region_name}: {field_count} fields, {total_area:.1f} hectares")
            else:
                print(f"{region_name}: Analysis failed")
    
    elif args.bbox:
        # Run analysis on specified bounding box
        results = detector.run_complete_pipeline(
            args.bbox,
            args.region,
            args.ndvi_threshold,
            args.min_field_area,
            args.max_field_area
        )
        
        if results['success']:
            print("\\nAnalysis completed successfully!")
            field_count = len(results['outputs']['field_results'])
            total_area = sum(field['area_hectares'] for field in results['outputs']['field_results'])
            print(f"Results: {field_count} fields detected, {total_area:.1f} total hectares")
        else:
            print(f"\\nAnalysis failed: {results['error']}")
    
    else:
        print("Please specify either --bbox coordinates or use --demo flag")
        print("Use --help for more information")


if __name__ == "__main__":
    main()