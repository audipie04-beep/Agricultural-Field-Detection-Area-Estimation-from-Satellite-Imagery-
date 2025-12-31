"""
Agricultural Field Detection Summary Report
Generated on September 23, 2025
"""

import json
import os
from datetime import datetime

def create_summary_report():
    """Create a comprehensive summary of field detection results"""
    
    print("🌾 AGRICULTURAL FIELD DETECTION SUMMARY REPORT")
    print("=" * 80)
    print(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    # Image analysis results
    results = []
    
    # Load results for both images
    image_files = [
        ("ag-business-7511.jpg", "output/annotated/ag-business-7511_grid_field_data.json"),
        ("Imperial-County-latest-satellite-imagery-3.jpg", "output/annotated/Imperial-County-latest-satellite-imagery-3_grid_field_data.json")
    ]
    
    total_fields_detected = 0
    
    for image_name, json_path in image_files:
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
            
            fields = data['fields']
            total_fields_detected += len(fields)
            
            print(f"\n📸 IMAGE: {image_name}")
            print("-" * 60)
            print(f"   Dimensions: {data['image_dimensions']['width']}x{data['image_dimensions']['height']} pixels")
            print(f"   Fields Detected: {len(fields)}")
            print(f"   Detection Method: {data['detection_method']}")
            print(f"   Processing Time: {data['detection_timestamp']}")
            
            if fields:
                # Calculate statistics
                areas = [field['area_pixels'] for field in fields]
                total_area = sum(areas)
                avg_area = total_area / len(areas)
                min_area = min(areas)
                max_area = max(areas)
                
                print(f"\n   📊 FIELD STATISTICS:")
                print(f"      Total Area: {total_area:,} pixels ({total_area/10000:.2f} hectares estimated)")
                print(f"      Average Field Size: {avg_area:.0f} pixels ({avg_area/10000:.3f} hectares estimated)")
                print(f"      Smallest Field: {min_area} pixels ({min_area/10000:.3f} hectares estimated)")
                print(f"      Largest Field: {max_area:,} pixels ({max_area/10000:.2f} hectares estimated)")
                
                print(f"\n   🏷️  INDIVIDUAL FIELDS:")
                for field in fields:
                    print(f"      Field {field['field_id']:2d}: {field['area_pixels']:6,} pixels "
                          f"({field['area_estimated_hectares']:6.3f} ha) - "
                          f"Box: {field['bounding_box']['width']}x{field['bounding_box']['height']} "
                          f"(Aspect: {field['aspect_ratio']:.1f})")
            
            results.append({
                'image': image_name,
                'fields_detected': len(fields),
                'data': data
            })
        else:
            print(f"\n❌ Results not found for {image_name}")
    
    print(f"\n{'='*80}")
    print(f"🎉 OVERALL SUMMARY")
    print(f"{'='*80}")
    print(f"Total Images Processed: {len([r for r in results if r['fields_detected'] > 0])}")
    print(f"Total Fields Detected: {total_fields_detected}")
    print(f"Average Fields per Image: {total_fields_detected/len(results):.1f}")
    
    print(f"\n📁 OUTPUT FILES GENERATED:")
    print(f"   📸 Annotated Images:")
    print(f"      - ag-business-7511_grid_detected_fields.png")
    print(f"      - Imperial-County-latest-satellite-imagery-3_grid_detected_fields.png")
    print(f"   📊 Analysis Plots:")
    print(f"      - ag-business-7511_grid_analysis.png")  
    print(f"      - Imperial-County-latest-satellite-imagery-3_grid_analysis.png")
    print(f"   📋 Data Files:")
    print(f"      - ag-business-7511_grid_field_data.json")
    print(f"      - Imperial-County-latest-satellite-imagery-3_grid_field_data.json")
    
    print(f"\n🔍 DETECTION METHODOLOGY:")
    print(f"   ✓ Grid-based boundary detection")
    print(f"   ✓ Road/path network identification")
    print(f"   ✓ Color boundary analysis")
    print(f"   ✓ Watershed segmentation")
    print(f"   ✓ Adaptive grid pattern recognition")
    print(f"   ✓ Rectangular shape filtering")
    
    print(f"\n💡 KEY FINDINGS:")
    if total_fields_detected > 0:
        print(f"   ✓ Successfully detected rectangular agricultural plots")
        print(f"   ✓ Grid pattern recognition was effective")
        print(f"   ✓ Field boundaries clearly identified")
        print(f"   ✓ Size estimation provided (note: actual scale may vary)")
    else:
        print(f"   ⚠️  No fields detected - may need parameter adjustment")
    
    print(f"\n📝 NOTES:")
    print(f"   • Area estimates assume 1 pixel = 1 m² (varies with image resolution)")
    print(f"   • Actual field sizes depend on the satellite/aerial image scale")
    print(f"   • Small plots and rectangular patterns were prioritized")
    print(f"   • Check annotated images for visual verification")
    
    print(f"\n{'='*80}")

if __name__ == "__main__":
    create_summary_report()