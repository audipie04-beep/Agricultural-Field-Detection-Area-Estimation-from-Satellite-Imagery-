"""
Enhanced Small Field Detection for Blog Images

This script uses multiple techniques to detect even smaller agricultural fields:
- Multi-scale color analysis
- Edge detection
- Texture analysis  
- Watershed segmentation
- Connected component analysis
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import segmentation, filters, measure, morphology, feature
from scipy import ndimage

def detect_small_fields():
    """Enhanced detection for smaller agricultural fields."""
    print("🌾 ENHANCED SMALL FIELD DETECTION")
    print("=" * 50)
    
    try:
        # Image path
        image_path = "data/test_images/blog3_2.png"
        
        if not os.path.exists(image_path):
            print(f"❌ Blog image not found: {image_path}")
            return False
        
        print(f"\\n1. 📁 Loading blog image: {image_path}")
        
        # Load image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        print(f"   Image size: {image_rgb.shape}")
        
        print("\\n2. 🔍 Multi-scale field detection...")
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        
        # Method 1: Enhanced color-based detection
        color_fields = enhanced_color_detection(image_rgb, hsv)
        
        # Method 2: Edge-based field detection
        edge_fields = edge_based_detection(image_rgb)
        
        # Method 3: Texture-based detection
        texture_fields = texture_based_detection(image_rgb)
        
        # Method 4: Watershed segmentation
        watershed_fields = watershed_segmentation(image_rgb)
        
        print("\\n3. 🔗 Combining detection methods...")
        
        # Combine all detection methods
        combined_mask = cv2.bitwise_or(color_fields, edge_fields)
        combined_mask = cv2.bitwise_or(combined_mask, texture_fields)
        combined_mask = cv2.bitwise_or(combined_mask, watershed_fields)
        
        # Apply morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        print("\\n4. 🔎 Finding field contours with multiple scales...")
        
        # Find contours with multiple minimum sizes
        all_contours = []
        
        # Very small fields (50+ pixels)
        contours1, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours1:
            if cv2.contourArea(contour) > 50:
                all_contours.append(contour)
        
        # Apply additional filtering and grouping
        final_contours = filter_and_group_contours(all_contours, image_rgb.shape)
        
        print(f"   Found {len(final_contours)} field areas (including small fields)")
        
        print("\\n5. 🎨 Creating enhanced annotated image...")
        
        # Create annotated visualization
        annotated_image = create_enhanced_annotation(image_rgb, final_contours, 
                                                   [color_fields, edge_fields, texture_fields, watershed_fields])
        
        print("\\n6. 📊 Creating comprehensive analysis...")
        create_enhanced_analysis_plots(image_rgb, hsv, color_fields, edge_fields, 
                                     texture_fields, watershed_fields, combined_mask, final_contours)
        
        print("\\n✅ ENHANCED SMALL FIELD DETECTION COMPLETE!")
        print(f"📊 Total fields detected: {len(final_contours)}")
        print(f"🎨 Check output/annotated/ folder for enhanced results")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        print(traceback.format_exc())
        return False


def enhanced_color_detection(image_rgb, hsv):
    """Enhanced color detection with multiple thresholds."""
    h, w = image_rgb.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Multiple green ranges
    green_ranges = [
        ([35, 20, 20], [85, 255, 255]),  # Broad green
        ([25, 15, 15], [95, 255, 255]),  # Very broad green
        ([45, 30, 30], [75, 255, 255]),  # Specific green
    ]
    
    for lower, upper in green_ranges:
        temp_mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.bitwise_or(mask, temp_mask)
    
    # Brown/soil ranges
    brown_ranges = [
        ([5, 30, 15], [35, 255, 220]),   # Broad brown
        ([0, 20, 20], [20, 200, 180]),   # Reddish soil
        ([20, 40, 40], [40, 200, 200]),  # Yellow-brown
    ]
    
    for lower, upper in brown_ranges:
        temp_mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.bitwise_or(mask, temp_mask)
    
    # RGB-based detection
    r, g, b = cv2.split(image_rgb)
    
    # Vegetation (green dominant)
    vegetation = (g > r + 5) & (g > b + 5) & (g > 30)
    mask = cv2.bitwise_or(mask, (vegetation.astype(np.uint8) * 255))
    
    # Soil (warm colors)
    soil = (r > b + 10) & (g > b + 10) & (r > 40) & (g > 40)
    mask = cv2.bitwise_or(mask, (soil.astype(np.uint8) * 255))
    
    return mask


def edge_based_detection(image_rgb):
    """Detect field boundaries using edge detection."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Multiple edge detection methods
    # Canny edges
    edges1 = cv2.Canny(gray, 30, 100)
    
    # Sobel edges
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    edges2 = np.sqrt(sobelx**2 + sobely**2)
    edges2 = ((edges2 / edges2.max()) * 255).astype(np.uint8)
    edges2 = cv2.threshold(edges2, 50, 255, cv2.THRESH_BINARY)[1]
    
    # Combine edges
    combined_edges = cv2.bitwise_or(edges1, edges2)
    
    # Dilate to connect nearby edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined_edges = cv2.dilate(combined_edges, kernel, iterations=1)
    
    # Fill enclosed areas
    contours, _ = cv2.findContours(combined_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(gray)
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if 100 < area < 20000:  # Field-like sizes
            cv2.fillPoly(mask, [contour], 255)
    
    return mask


def texture_based_detection(image_rgb):
    """Detect fields based on texture patterns."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Local Binary Pattern for texture
    try:
        lbp = feature.local_binary_pattern(gray, P=8, R=1, method='uniform')
        lbp_normalized = ((lbp / lbp.max()) * 255).astype(np.uint8)
        
        # Threshold for uniform textures (typical of fields)
        uniform_texture = cv2.threshold(lbp_normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    except:
        # Fallback to simple texture measure
        uniform_texture = cv2.Laplacian(gray, cv2.CV_64F)
        uniform_texture = np.abs(uniform_texture)
        uniform_texture = ((uniform_texture / uniform_texture.max()) * 255).astype(np.uint8)
        uniform_texture = cv2.threshold(uniform_texture, 30, 255, cv2.THRESH_BINARY_INV)[1]
    
    # Clean up texture mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    uniform_texture = cv2.morphologyEx(uniform_texture, cv2.MORPH_OPEN, kernel)
    uniform_texture = cv2.morphologyEx(uniform_texture, cv2.MORPH_CLOSE, kernel)
    
    return uniform_texture


def watershed_segmentation(image_rgb):
    """Use watershed algorithm to segment potential field areas."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    
    # Apply Gaussian blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Threshold
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Distance transform
    dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
    
    # Find peaks
    _, sure_fg = cv2.threshold(dist_transform, 0.4 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Find unknown region
    unknown = cv2.subtract(thresh, sure_fg)
    
    # Marker labelling
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    # Apply watershed
    markers = cv2.watershed(image_rgb, markers)
    
    # Create mask from watershed result
    watershed_mask = np.zeros_like(gray)
    watershed_mask[markers > 1] = 255
    
    return watershed_mask


def filter_and_group_contours(contours, image_shape):
    """Filter and group contours to remove noise and merge nearby fields."""
    h, w = image_shape[:2]
    
    # Filter by area and aspect ratio
    filtered_contours = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 50:  # Too small
            continue
            
        # Check aspect ratio
        x, y, cw, ch = cv2.boundingRect(contour)
        aspect_ratio = max(cw, ch) / min(cw, ch)
        
        if aspect_ratio > 10:  # Too elongated (likely noise)
            continue
            
        # Check if contour is near image border (likely partial)
        if x < 5 or y < 5 or x + cw > w - 5 or y + ch > h - 5:
            # Border contour - be more selective
            if area < 200:
                continue
        
        filtered_contours.append(contour)
    
    return filtered_contours


def create_enhanced_annotation(image, contours, detection_masks):
    """Create enhanced annotated image showing all detected fields."""
    output_dir = "output/annotated"
    os.makedirs(output_dir, exist_ok=True)
    
    annotated = image.copy()
    
    # Enhanced color palette for more fields
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
        (0, 255, 255), (255, 128, 0), (128, 255, 0), (0, 128, 255), (255, 0, 128),
        (128, 0, 255), (255, 128, 128), (128, 255, 128), (128, 128, 255), (200, 200, 0),
        (200, 0, 200), (0, 200, 200), (150, 100, 50), (50, 150, 100), (100, 50, 150)
    ]
    
    print(f"   Drawing {len(contours)} field annotations...")
    
    field_areas = []
    
    for i, contour in enumerate(contours):
        color = colors[i % len(colors)]
        
        # Draw contour with thicker line for visibility
        cv2.drawContours(annotated, [contour], -1, color, 2)
        
        # Fill with transparency
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [contour], color)
        annotated = cv2.addWeighted(annotated, 0.85, overlay, 0.15, 0)
        
        # Calculate area
        area_pixels = cv2.contourArea(contour)
        area_units = area_pixels * 0.1  # Approximate conversion
        field_areas.append(area_units)
        
        # Add text label
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Create compact label for small fields
            if area_pixels < 500:
                label = f"S{i+1}"  # Small field
                font_scale = 0.4
            else:
                label = f"F{i+1}: {area_units:.0f}u"
                font_scale = 0.5
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            thickness = 1
            
            # Get text size
            (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Draw text background (smaller for small fields)
            padding = 3 if area_pixels < 500 else 5
            cv2.rectangle(annotated, 
                         (cx - text_width//2 - padding, cy - text_height//2 - padding),
                         (cx + text_width//2 + padding, cy + text_height//2 + padding),
                         (255, 255, 255), -1)
            cv2.rectangle(annotated, 
                         (cx - text_width//2 - padding, cy - text_height//2 - padding),
                         (cx + text_width//2 + padding, cy + text_height//2 + padding),
                         (0, 0, 0), 1)
            
            # Text
            cv2.putText(annotated, label, (cx - text_width//2, cy + text_height//2), 
                       font, font_scale, (0, 0, 0), thickness)
    
    # Add enhanced summary
    add_enhanced_summary(annotated, len(contours), field_areas)
    
    # Save
    output_path = os.path.join(output_dir, "enhanced_small_fields.png")
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, annotated_bgr)
    
    print(f"   ✅ Enhanced annotated image saved: {output_path}")
    return output_path


def add_enhanced_summary(image, num_fields, areas):
    """Add enhanced summary with small field statistics."""
    if not areas:
        return
    
    total_area = sum(areas)
    avg_area = total_area / len(areas) if areas else 0
    small_fields = sum(1 for area in areas if area < 50)
    large_fields = len(areas) - small_fields
    
    lines = [
        "ENHANCED FIELD DETECTION",
        f"Total Fields: {num_fields}",
        f"Small Fields: {small_fields}",
        f"Large Fields: {large_fields}",
        f"Total Area: {total_area:.0f} units",
        f"Avg Size: {avg_area:.1f} units"
    ]
    
    # Position
    x, y = 15, 25
    line_height = 20
    
    # Background
    max_width = 250
    total_height = len(lines) * line_height + 10
    
    overlay = image.copy()
    cv2.rectangle(overlay, (x-8, y-15), (x+max_width, y+total_height), (0, 0, 0), -1)
    image[:] = cv2.addWeighted(image, 0.8, overlay, 0.2, 0)
    cv2.rectangle(image, (x-8, y-15), (x+max_width, y+total_height), (255, 255, 255), 2)
    
    # Text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    
    for i, line in enumerate(lines):
        y_pos = y + i * line_height
        color = (255, 255, 0) if i == 0 else (255, 255, 255)
        cv2.putText(image, line, (x, y_pos), font, font_scale, color, thickness)


def create_enhanced_analysis_plots(image_rgb, hsv, color_mask, edge_mask, texture_mask, 
                                 watershed_mask, combined_mask, contours):
    """Create comprehensive analysis showing all detection methods."""
    output_dir = "output/annotated"
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(3, 3, figsize=(20, 20))
    
    # Original image
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title("Original Blog Image")
    axes[0, 0].axis('off')
    
    # Color detection
    axes[0, 1].imshow(color_mask, cmap='Greens')
    axes[0, 1].set_title("Enhanced Color Detection")
    axes[0, 1].axis('off')
    
    # Edge detection
    axes[0, 2].imshow(edge_mask, cmap='Blues')
    axes[0, 2].set_title("Edge-Based Detection")
    axes[0, 2].axis('off')
    
    # Texture detection
    axes[1, 0].imshow(texture_mask, cmap='Purples')
    axes[1, 0].set_title("Texture-Based Detection")
    axes[1, 0].axis('off')
    
    # Watershed segmentation
    axes[1, 1].imshow(watershed_mask, cmap='Oranges')
    axes[1, 1].set_title("Watershed Segmentation")
    axes[1, 1].axis('off')
    
    # Combined mask
    axes[1, 2].imshow(combined_mask, cmap='viridis')
    axes[1, 2].set_title("Combined All Methods")
    axes[1, 2].axis('off')
    
    # Final result with all contours
    result_image = image_rgb.copy()
    colors_rgb = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
        (0, 255, 255), (255, 128, 0), (128, 255, 0), (0, 128, 255), (255, 0, 128),
        (128, 0, 255), (255, 128, 128), (128, 255, 128), (128, 128, 255), (200, 200, 0)
    ]
    
    for i, contour in enumerate(contours):
        color = colors_rgb[i % len(colors_rgb)]
        cv2.drawContours(result_image, [contour], -1, color, 2)
    
    axes[2, 0].imshow(result_image)
    axes[2, 0].set_title(f"All Detected Fields ({len(contours)} total)")
    axes[2, 0].axis('off')
    
    # Size distribution
    if contours:
        areas = [cv2.contourArea(c) for c in contours]
        axes[2, 1].hist(areas, bins=10, alpha=0.7, color='green', edgecolor='black')
        axes[2, 1].set_title(f"Field Size Distribution")
        axes[2, 1].set_xlabel("Area (pixels)")
        axes[2, 1].set_ylabel("Number of Fields")
        axes[2, 1].grid(True, alpha=0.3)
    
    # Detection statistics
    axes[2, 2].axis('off')
    stats_text = f"""
ENHANCED DETECTION RESULTS:

Total Fields Detected: {len(contours)}

Detection Method Contributions:
• Color Detection: {np.sum(color_mask > 0)} pixels
• Edge Detection: {np.sum(edge_mask > 0)} pixels  
• Texture Analysis: {np.sum(texture_mask > 0)} pixels
• Watershed: {np.sum(watershed_mask > 0)} pixels

Combined Coverage: 
{(np.sum(combined_mask > 0) / combined_mask.size * 100):.1f}% of image

Small Fields (< 500px): {sum(1 for c in contours if cv2.contourArea(c) < 500)}
Large Fields (≥ 500px): {sum(1 for c in contours if cv2.contourArea(c) >= 500)}
"""
    axes[2, 2].text(0.05, 0.95, stats_text, transform=axes[2, 2].transAxes, 
                    fontsize=9, verticalalignment='top', fontfamily='monospace')
    axes[2, 2].set_title("Enhanced Detection Statistics")
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "enhanced_analysis.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Enhanced analysis plots saved: {output_path}")
    return output_path


if __name__ == "__main__":
    success = detect_small_fields()
    if success:
        print("\\n🎉 Enhanced small field detection completed!")
        print("📁 Check the 'output/annotated/' folder for:")
        print("   • enhanced_small_fields.png (all detected fields)")
        print("   • enhanced_analysis.png (comprehensive analysis)")
    else:
        print("\\n❌ Enhanced detection failed. Check error messages above.")