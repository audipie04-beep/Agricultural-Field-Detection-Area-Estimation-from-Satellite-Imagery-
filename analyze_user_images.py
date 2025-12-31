"""
Enhanced Agricultural Field Detection for User Images
Specialized script to detect rectangular agricultural plots in satellite/aerial imagery
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import segmentation, filters, measure, morphology, feature
from scipy import ndimage
import json
from datetime import datetime

def detect_rectangular_fields(image_path, output_dir="output/annotated"):
    """
    Enhanced detection specifically for rectangular agricultural fields
    """
    print(f"🌾 ANALYZING: {os.path.basename(image_path)}")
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
    
    # Convert to different color spaces for analysis
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    print("\n2. 🔍 Multi-method field detection...")
    
    # Method 1: Green vegetation detection (for agricultural fields)
    green_mask = detect_green_fields(image_rgb, hsv)
    
    # Method 2: Edge-based rectangular detection
    edge_mask = detect_rectangular_edges(gray)
    
    # Method 3: Color segmentation
    color_mask = detect_color_segments(image_rgb, hsv)
    
    # Method 4: Texture analysis
    texture_mask = detect_field_textures(gray)
    
    # Method 5: Line detection for field boundaries
    line_mask = detect_field_boundaries(gray)
    
    print("\n3. 🔗 Combining detection methods...")
    
    # Combine all detection methods with weights
    combined_mask = np.zeros_like(gray, dtype=np.uint8)
    
    # Weight the different methods (more aggressive combination)
    combined_mask = cv2.add(combined_mask, (green_mask * 0.4).astype(np.uint8))
    combined_mask = cv2.add(combined_mask, (edge_mask * 0.3).astype(np.uint8))
    combined_mask = cv2.add(combined_mask, (color_mask * 0.2).astype(np.uint8))
    combined_mask = cv2.add(combined_mask, (texture_mask * 0.1).astype(np.uint8))
    combined_mask = cv2.add(combined_mask, (line_mask * 0.2).astype(np.uint8))
    
    # Lower threshold for more sensitivity
    _, combined_mask = cv2.threshold(combined_mask, 20, 255, cv2.THRESH_BINARY)
    
    # Clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))  # Smaller kernel
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    
    print("\n4. 📐 Finding rectangular field contours...")
    
    # Find contours
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours for rectangular fields
    rectangular_fields = []
    min_area = max(50, (width * height) / 50000)  # More sensitive minimum (larger denominator = smaller min size)
    max_area = (width * height) / 2      # Maximum field size (1/2 of image)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        if min_area < area < max_area:
            # Check if contour is roughly rectangular
            epsilon = 0.03 * cv2.arcLength(contour, True)  # Slightly more tolerance
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check rectangularity
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            rectangularity = area / hull_area if hull_area > 0 else 0
            
            # Check aspect ratio
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = np.int0(box)
            
            # Calculate aspect ratio
            width_rect = np.linalg.norm(box[0] - box[1])
            height_rect = np.linalg.norm(box[1] - box[2])
            aspect_ratio = max(width_rect, height_rect) / min(width_rect, height_rect) if min(width_rect, height_rect) > 0 else 0
            
            # More lenient acceptance criteria for field detection
            if rectangularity > 0.4 and aspect_ratio < 8.0:  # More lenient rectangularity and aspect ratio
                rectangular_fields.append({
                    'contour': contour,
                    'area': area,
                    'rectangularity': rectangularity,
                    'aspect_ratio': aspect_ratio,
                    'bounding_box': cv2.boundingRect(contour)
                })
    
    print(f"   Found {len(rectangular_fields)} rectangular field candidates")
    
    print("\n5. 🎨 Creating annotated visualization...")
    
    # Create annotated image
    annotated = image_rgb.copy()
    
    # Draw all detected fields with different colors based on size
    field_info = []
    
    for i, field in enumerate(rectangular_fields):
        contour = field['contour']
        area = field['area']
        
        # Color based on field size
        if area < (width * height) / 1000:  # Small fields
            color = (255, 255, 0)  # Yellow
        elif area < (width * height) / 500:  # Medium fields
            color = (0, 255, 0)    # Green
        else:  # Large fields
            color = (255, 0, 0)    # Red
        
        # Draw contour
        cv2.drawContours(annotated, [contour], -1, color, 2)
        
        # Draw bounding rectangle
        x, y, w, h = field['bounding_box']
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 1)
        
        # Add field number
        cv2.putText(annotated, f"F{i+1}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Calculate area in pixels and estimated real area
        area_pixels = area
        # Rough estimation: assume 1 pixel = 1 square meter (this varies greatly with image resolution)
        area_estimated_m2 = area_pixels
        area_estimated_hectares = area_estimated_m2 / 10000
        
        field_info.append({
            'field_id': i + 1,
            'area_pixels': int(area_pixels),
            'area_estimated_m2': int(area_estimated_m2),
            'area_estimated_hectares': round(area_estimated_hectares, 3),
            'rectangularity': round(field['rectangularity'], 3),
            'aspect_ratio': round(field['aspect_ratio'], 2),
            'bounding_box': field['bounding_box']
        })
    
    print("\n6. 💾 Saving results...")
    
    # Create filename base
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # Save annotated image
    annotated_path = os.path.join(output_dir, f"{base_name}_annotated_fields.png")
    plt.figure(figsize=(15, 10))
    plt.imshow(annotated)
    plt.title(f"Agricultural Field Detection: {base_name}\n{len(rectangular_fields)} Rectangular Fields Detected", 
              fontsize=14, fontweight='bold')
    plt.axis('off')
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='yellow', label='Small Fields'),
        Patch(facecolor='green', label='Medium Fields'),
        Patch(facecolor='red', label='Large Fields')
    ]
    plt.legend(handles=legend_elements, loc='upper right')
    
    plt.tight_layout()
    plt.savefig(annotated_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save field data
    data_path = os.path.join(output_dir, f"{base_name}_field_data.json")
    result_data = {
        'image_path': image_path,
        'detection_timestamp': datetime.now().isoformat(),
        'image_dimensions': {'width': width, 'height': height},
        'total_fields_detected': len(rectangular_fields),
        'detection_methods_used': ['green_vegetation', 'edge_detection', 'color_segmentation', 'texture_analysis', 'boundary_detection'],
        'fields': field_info
    }
    
    with open(data_path, 'w') as f:
        json.dump(result_data, f, indent=2)
    
    # Create analysis plots
    analysis_path = os.path.join(output_dir, f"{base_name}_analysis.png")
    create_analysis_plots(image_rgb, gray, green_mask, edge_mask, color_mask, texture_mask, combined_mask, analysis_path)
    
    print(f"\n✅ ANALYSIS COMPLETE!")
    print(f"📊 Fields detected: {len(rectangular_fields)}")
    print(f"🎨 Annotated image: {annotated_path}")
    print(f"📋 Field data: {data_path}")
    print(f"📈 Analysis plots: {analysis_path}")
    
    return True

def detect_green_fields(image_rgb, hsv):
    """Detect green vegetation areas (agricultural fields)"""
    # Define broader green color range in HSV to catch more vegetation
    lower_green1 = np.array([25, 30, 30])  # Broader range
    upper_green1 = np.array([95, 255, 255])
    
    # Additional range for very light greens and yellows (crops)
    lower_green2 = np.array([15, 15, 15])  # Include yellowish greens
    upper_green2 = np.array([105, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_green1, upper_green1)
    mask2 = cv2.inRange(hsv, lower_green2, upper_green2)
    
    green_mask = cv2.bitwise_or(mask1, mask2)
    
    # Clean up the mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # Smaller kernel
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
    
    return green_mask

def detect_rectangular_edges(gray):
    """Detect rectangular structures using edge detection"""
    # Apply bilateral filter to reduce noise while keeping edges sharp
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Edge detection with multiple scales
    edges1 = cv2.Canny(filtered, 30, 100)  # More sensitive
    edges2 = cv2.Canny(filtered, 50, 150)  # Standard
    
    # Combine edges
    edges = cv2.bitwise_or(edges1, edges2)
    
    # Detect lines using Hough transform
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=20, maxLineGap=5)
    
    # Create line mask
    line_mask = np.zeros_like(gray)
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_mask, (x1, y1), (x2, y2), 255, 2)
    
    # Dilate to connect nearby lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    line_mask = cv2.dilate(line_mask, kernel, iterations=1)
    
    return line_mask

def detect_color_segments(image_rgb, hsv):
    """Detect uniform color segments that might be fields"""
    # K-means clustering for color segmentation
    data = image_rgb.reshape((-1, 3))
    data = np.float32(data)
    
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    k = 8  # Number of color clusters
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    # Convert back to image
    segmented = centers[labels.flatten()]
    segmented = segmented.reshape(image_rgb.shape)
    segmented = np.uint8(segmented)
    
    # Convert to grayscale and create mask
    segmented_gray = cv2.cvtColor(segmented, cv2.COLOR_RGB2GRAY)
    
    # Create mask by thresholding different intensity levels
    mask = np.zeros_like(segmented_gray)
    
    # Find regions with similar colors (potential fields)
    for i in range(k):
        cluster_mask = (labels.reshape(image_rgb.shape[:2]) == i).astype(np.uint8) * 255
        
        # Only keep larger regions
        contours, _ = cv2.findContours(cluster_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if cv2.contourArea(contour) > 500:
                cv2.fillPoly(mask, [contour], 255)
    
    return mask

def detect_field_textures(gray):
    """Detect field textures using local binary patterns"""
    # Apply texture analysis
    # Calculate gradient magnitude
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    
    # Normalize
    gradient_magnitude = cv2.normalize(gradient_magnitude, None, 0, 255, cv2.NORM_MINMAX)
    gradient_magnitude = np.uint8(gradient_magnitude)
    
    # Create texture mask based on low gradient (uniform areas)
    _, texture_mask = cv2.threshold(gradient_magnitude, 30, 255, cv2.THRESH_BINARY_INV)
    
    # Clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    texture_mask = cv2.morphologyEx(texture_mask, cv2.MORPH_OPEN, kernel)
    
    return texture_mask

def detect_field_boundaries(gray):
    """Detect field boundaries using line detection"""
    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    
    # Hough line detection
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=50, maxLineGap=10)
    
    # Create mask from detected lines
    line_mask = np.zeros_like(gray)
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(line_mask, (x1, y1), (x2, y2), 255, 2)
    
    # Dilate to create field regions
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    line_mask = cv2.dilate(line_mask, kernel, iterations=2)
    
    return line_mask

def create_analysis_plots(image_rgb, gray, green_mask, edge_mask, color_mask, texture_mask, combined_mask, output_path):
    """Create detailed analysis plots showing each detection method"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Original image
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Grayscale
    axes[0, 1].imshow(gray, cmap='gray')
    axes[0, 1].set_title('Grayscale')
    axes[0, 1].axis('off')
    
    # Green vegetation mask
    axes[0, 2].imshow(green_mask, cmap='Greens')
    axes[0, 2].set_title('Green Vegetation')
    axes[0, 2].axis('off')
    
    # Edge detection mask
    axes[0, 3].imshow(edge_mask, cmap='gray')
    axes[0, 3].set_title('Edge Detection')
    axes[0, 3].axis('off')
    
    # Color segmentation mask
    axes[1, 0].imshow(color_mask, cmap='viridis')
    axes[1, 0].set_title('Color Segmentation')
    axes[1, 0].axis('off')
    
    # Texture analysis mask
    axes[1, 1].imshow(texture_mask, cmap='plasma')
    axes[1, 1].set_title('Texture Analysis')
    axes[1, 1].axis('off')
    
    # Combined mask
    axes[1, 2].imshow(combined_mask, cmap='hot')
    axes[1, 2].set_title('Combined Detection')
    axes[1, 2].axis('off')
    
    # Final result overlay
    result_overlay = image_rgb.copy()
    result_overlay[combined_mask > 0] = [255, 255, 0]  # Yellow overlay for detected areas
    axes[1, 3].imshow(result_overlay)
    axes[1, 3].set_title('Detection Overlay')
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main function to process user images"""
    # Image paths from user
    image_paths = [
        "data/test_images/ag-business-7511.jpg",
        "data/test_images/Imperial-County-latest-satellite-imagery-3.jpg"
    ]
    
    # Process each image
    for image_path in image_paths:
        if os.path.exists(image_path):
            print(f"\n{'='*80}")
            print(f"PROCESSING: {os.path.basename(image_path)}")
            print(f"{'='*80}")
            
            success = detect_rectangular_fields(image_path)
            
            if success:
                print(f"✅ Successfully processed {os.path.basename(image_path)}")
            else:
                print(f"❌ Failed to process {os.path.basename(image_path)}")
        else:
            print(f"❌ Image not found: {image_path}")
    
    print(f"\n{'='*80}")
    print("🎉 ALL PROCESSING COMPLETE!")
    print("📁 Check the 'output/annotated/' folder for results")
    print(f"{'='*80}")

if __name__ == "__main__":
    main()