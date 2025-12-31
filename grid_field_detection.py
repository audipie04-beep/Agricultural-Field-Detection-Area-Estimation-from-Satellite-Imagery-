"""
Grid-Based Agricultural Field Detection
Specialized for detecting rectangular field plots in a grid pattern
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
from datetime import datetime

def detect_grid_fields(image_path, output_dir="output/annotated"):
    """
    Detect agricultural fields arranged in a grid pattern
    """
    print(f"🌾 GRID FIELD DETECTION: {os.path.basename(image_path)}")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load image
    print("1. 📁 Loading image...")
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        return False
        
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image_rgb.shape[:2]
    print(f"   Image size: {width}x{height} pixels")
    
    # Convert to different color spaces
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    print("\n2. 🔍 Detecting field boundaries...")
    
    # Method 1: Detect roads/paths (darker lines between fields)
    road_mask = detect_road_network(gray)
    
    # Method 2: Color variation detection
    color_boundaries = detect_color_boundaries(image_rgb)
    
    # Method 3: Watershed segmentation on different regions
    watershed_mask = apply_watershed_segmentation(image_rgb, gray)
    
    # Method 4: Adaptive grid detection
    grid_mask = detect_adaptive_grid(gray)
    
    print("\n3. 🔗 Combining boundary detection...")
    
    # Combine boundary detection methods
    boundary_mask = cv2.bitwise_or(road_mask, color_boundaries)
    boundary_mask = cv2.bitwise_or(boundary_mask, grid_mask)
    
    # Invert to get field regions instead of boundaries
    field_regions = cv2.bitwise_not(boundary_mask)
    
    # Combine with watershed
    field_regions = cv2.bitwise_and(field_regions, watershed_mask)
    
    # Clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    field_regions = cv2.morphologyEx(field_regions, cv2.MORPH_CLOSE, kernel)
    field_regions = cv2.morphologyEx(field_regions, cv2.MORPH_OPEN, kernel)
    
    print("\n4. 📐 Finding field regions...")
    
    # Find contours
    contours, _ = cv2.findContours(field_regions, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter and classify fields
    detected_fields = []
    min_area = max(100, (width * height) / 100000)  # Very sensitive minimum
    max_area = (width * height) / 3      # Maximum field size
    
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        
        if min_area < area < max_area:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate metrics
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0
            
            # Check if it's a reasonable field shape
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            # More lenient criteria
            if solidity > 0.3 and aspect_ratio < 10.0:
                detected_fields.append({
                    'id': i + 1,
                    'contour': contour,
                    'area': area,
                    'bounding_box': (x, y, w, h),
                    'aspect_ratio': aspect_ratio,
                    'solidity': solidity
                })
    
    print(f"   Found {len(detected_fields)} field regions")
    
    print("\n5. 🎨 Creating enhanced visualization...")
    
    # Create multiple visualizations
    create_field_visualizations(image_rgb, detected_fields, road_mask, color_boundaries, 
                               watershed_mask, grid_mask, field_regions, output_dir, image_path)
    
    # Save field data
    save_field_data(detected_fields, image_path, width, height, output_dir)
    
    print(f"\n✅ GRID DETECTION COMPLETE!")
    print(f"📊 Fields detected: {len(detected_fields)}")
    
    return True

def detect_road_network(gray):
    """Detect roads/paths between fields (darker linear features)"""
    # Apply morphological operations to enhance linear features
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    
    # Detect horizontal and vertical lines
    horizontal = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_h)
    vertical = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_v)
    
    # Combine
    lines = cv2.add(horizontal, vertical)
    
    # Threshold to get dark lines (roads)
    _, road_mask = cv2.threshold(lines, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Invert so roads are white
    road_mask = cv2.bitwise_not(road_mask)
    
    # Dilate to make roads thicker
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    road_mask = cv2.dilate(road_mask, kernel, iterations=1)
    
    return road_mask

def detect_color_boundaries(image_rgb):
    """Detect boundaries based on color changes"""
    # Convert to LAB color space for better color difference detection
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    
    # Apply bilateral filter
    lab_filtered = cv2.bilateralFilter(lab, 15, 80, 80)
    
    # Detect edges in LAB space
    l_channel = lab_filtered[:, :, 0]
    edges = cv2.Canny(l_channel, 30, 100)
    
    # Dilate edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    
    return edges

def apply_watershed_segmentation(image_rgb, gray):
    """Apply watershed segmentation to separate field regions"""
    # Apply bilateral filter
    filtered = cv2.bilateralFilter(image_rgb, 20, 80, 80)
    
    # Convert to grayscale
    gray_filtered = cv2.cvtColor(filtered, cv2.COLOR_RGB2GRAY)
    
    # Apply threshold
    _, thresh = cv2.threshold(gray_filtered, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Noise removal
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # Sure background area
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    
    # Finding sure foreground area
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    
    # Finding unknown region
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # Marker labelling
    _, markers = cv2.connectedComponents(sure_fg)
    
    # Add one to all labels so that sure background is not 0, but 1
    markers = markers + 1
    
    # Now, mark the region of unknown with zero
    markers[unknown == 255] = 0
    
    # Apply watershed
    markers = cv2.watershed(filtered, markers)
    
    # Create mask from watershed result
    watershed_mask = np.zeros_like(gray)
    watershed_mask[markers > 1] = 255
    
    return watershed_mask

def detect_adaptive_grid(gray):
    """Detect grid pattern using adaptive methods"""
    # Apply adaptive threshold
    adaptive_thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY, 11, 2)
    
    # Detect grid lines using HoughLinesP
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=100, maxLineGap=10)
    
    # Create line mask
    line_mask = np.zeros_like(gray)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_mask, (x1, y1), (x2, y2), 255, 2)
    
    # Combine with adaptive threshold
    grid_mask = cv2.bitwise_or(adaptive_thresh, line_mask)
    
    return cv2.bitwise_not(grid_mask)  # Invert so grid lines are white

def create_field_visualizations(image_rgb, detected_fields, road_mask, color_boundaries, 
                               watershed_mask, grid_mask, field_regions, output_dir, image_path):
    """Create comprehensive visualizations"""
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # Main annotated image
    annotated = image_rgb.copy()
    
    # Draw detected fields with different colors
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), 
              (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0)]
    
    for i, field in enumerate(detected_fields):
        color = colors[i % len(colors)]
        contour = field['contour']
        
        # Draw contour
        cv2.drawContours(annotated, [contour], -1, color, 2)
        
        # Draw bounding box
        x, y, w, h = field['bounding_box']
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 1)
        
        # Add field ID
        cv2.putText(annotated, f"F{field['id']}", (x + 5, y + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Save main annotated image
    annotated_path = os.path.join(output_dir, f"{base_name}_grid_detected_fields.png")
    plt.figure(figsize=(16, 12))
    plt.imshow(annotated)
    plt.title(f"Grid-Based Field Detection: {base_name}\n{len(detected_fields)} Fields Detected", 
              fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(annotated_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Analysis plots
    analysis_path = os.path.join(output_dir, f"{base_name}_grid_analysis.png")
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Original image
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Road detection
    axes[0, 1].imshow(road_mask, cmap='gray')
    axes[0, 1].set_title('Road Network')
    axes[0, 1].axis('off')
    
    # Color boundaries
    axes[0, 2].imshow(color_boundaries, cmap='gray')
    axes[0, 2].set_title('Color Boundaries')
    axes[0, 2].axis('off')
    
    # Watershed
    axes[0, 3].imshow(watershed_mask, cmap='viridis')
    axes[0, 3].set_title('Watershed Segmentation')
    axes[0, 3].axis('off')
    
    # Grid detection
    axes[1, 0].imshow(grid_mask, cmap='plasma')
    axes[1, 0].set_title('Grid Detection')
    axes[1, 0].axis('off')
    
    # Field regions
    axes[1, 1].imshow(field_regions, cmap='hot')
    axes[1, 1].set_title('Final Field Regions')
    axes[1, 1].axis('off')
    
    # Final result
    axes[1, 2].imshow(annotated)
    axes[1, 2].set_title(f'Detected Fields ({len(detected_fields)})')
    axes[1, 2].axis('off')
    
    # Field size distribution
    if detected_fields:
        areas = [field['area'] for field in detected_fields]
        axes[1, 3].hist(areas, bins=10, alpha=0.7, color='green')
        axes[1, 3].set_title('Field Size Distribution')
        axes[1, 3].set_xlabel('Area (pixels)')
        axes[1, 3].set_ylabel('Count')
    else:
        axes[1, 3].text(0.5, 0.5, 'No fields detected', ha='center', va='center', transform=axes[1, 3].transAxes)
        axes[1, 3].set_title('Field Size Distribution')
    
    plt.tight_layout()
    plt.savefig(analysis_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   📸 Main image: {annotated_path}")
    print(f"   📊 Analysis: {analysis_path}")

def save_field_data(detected_fields, image_path, width, height, output_dir):
    """Save field detection data to JSON"""
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    data_path = os.path.join(output_dir, f"{base_name}_grid_field_data.json")
    
    # Convert contours to lists for JSON serialization
    field_data = []
    for field in detected_fields:
        field_info = {
            'field_id': field['id'],
            'area_pixels': int(field['area']),
            'area_estimated_m2': int(field['area']),  # Rough estimate
            'area_estimated_hectares': round(field['area'] / 10000, 3),
            'bounding_box': {
                'x': int(field['bounding_box'][0]),
                'y': int(field['bounding_box'][1]),
                'width': int(field['bounding_box'][2]),
                'height': int(field['bounding_box'][3])
            },
            'aspect_ratio': round(field['aspect_ratio'], 2),
            'solidity': round(field['solidity'], 3)
        }
        field_data.append(field_info)
    
    result_data = {
        'image_path': image_path,
        'detection_timestamp': datetime.now().isoformat(),
        'image_dimensions': {'width': width, 'height': height},
        'total_fields_detected': len(detected_fields),
        'detection_method': 'grid_based_detection',
        'fields': field_data
    }
    
    with open(data_path, 'w') as f:
        json.dump(result_data, f, indent=2)
    
    print(f"   💾 Data saved: {data_path}")

def main():
    """Main function to process user images with grid detection"""
    image_paths = [
        "data/test_images/ag-business-7511.jpg",
        "data/test_images/Imperial-County-latest-satellite-imagery-3.jpg"
    ]
    
    success_count = 0
    
    for image_path in image_paths:
        if os.path.exists(image_path):
            print(f"\n{'='*80}")
            print(f"PROCESSING: {os.path.basename(image_path)}")
            print(f"{'='*80}")
            
            success = detect_grid_fields(image_path)
            
            if success:
                success_count += 1
                print(f"✅ Successfully processed {os.path.basename(image_path)}")
            else:
                print(f"❌ Failed to process {os.path.basename(image_path)}")
        else:
            print(f"❌ Image not found: {image_path}")
    
    print(f"\n{'='*80}")
    print(f"🎉 PROCESSING COMPLETE! ({success_count}/{len(image_paths)} successful)")
    print("📁 Check the 'output/annotated/' folder for results")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()