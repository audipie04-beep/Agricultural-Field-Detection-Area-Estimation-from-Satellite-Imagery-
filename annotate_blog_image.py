"""
This script processes regu        print("\n2. Detecting potential field areas using color analysis...")       print("\n2. Detecting potential field areas using color analysis...")ar RGB images to detect 
and annotate potential agricultural fields using color-based segmentation.
"""

import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import segmentation, filters, measure, morphology
from scipy import ndimage

def annotate_blog_image():
    """Annotate fields in a regular RGB blog image."""
    print("ANNOTATING BLOG IMAGE FIELDS")
    print("=" * 50)
    
    try:
        # Image path
        image_path = "data/test_images/blog3_2.png"
        
        if not os.path.exists(image_path):
            print(f"Blog image not found: {image_path}")
            return False
                
        # Load image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        print(f"   Image size: {image_rgb.shape}")
        
        print("\\n2. 🔍 Detecting potential field areas using color analysis...")
        
        # Convert to different color spaces for analysis
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV) #this line finds the hue, saturation, and value channels(brightness)
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB) #this line finds the lightness, a (green-red), and b (blue-yellow) channels
        
        # Detect green areas (potential vegetation/fields)
        green_fields = detect_green_areas(image_rgb, hsv)
        
        # Detect brown/soil areas
        soil_areas = detect_soil_areas(image_rgb, hsv)
        
        # Detect additional field types (yellow crops, light fields, etc.)
        yellow_fields = detect_yellow_fields(image_rgb, hsv)
        light_fields = detect_light_fields(image_rgb, hsv)
        
        # Combine all field types
        combined_mask = cv2.bitwise_or(green_fields, soil_areas)
        combined_mask = cv2.bitwise_or(combined_mask, yellow_fields)
        combined_mask = cv2.bitwise_or(combined_mask, light_fields)
        
        # Clean up the mask (less aggressive for smaller fields)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # Smaller kernel
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by size (reduced for smaller fields)
        min_area = 100  # Reduced minimum area to detect smaller fields
        valid_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                # Less aggressive simplification to preserve smaller details
                epsilon = 0.01 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                valid_contours.append(approx)
        
        print(f"Found {len(valid_contours)} potential field areas")
        # Create annotated version
        annotated_image = create_annotated_visualization(image_rgb, valid_contours, combined_mask)
        
        create_analysis_plots(image_rgb, hsv, green_fields, soil_areas, yellow_fields, light_fields, combined_mask, valid_contours)
        
        print(f"Potential fields detected: {len(valid_contours)}")
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        print(traceback.format_exc())
        return False

def detect_green_areas(image_rgb, hsv):
    """Detect green vegetation areas with enhanced sensitivity for smaller fields."""
    # Expanded green color range in HSV for better detection
    lower_green1 = np.array([35, 25, 25])  # More inclusive range
    upper_green1 = np.array([85, 255, 255])
    
    # Create mask for green areas
    green_mask = cv2.inRange(hsv, lower_green1, upper_green1)
    
    # Additional green detection using RGB with lower thresholds
    r, g, b = cv2.split(image_rgb)
    
    # Green is dominant channel (more sensitive)
    green_dominant = (g > r) & (g > b) & (g > 40)  # Lower threshold for green because detecting green
    green_rgb_mask = green_dominant.astype(np.uint8) * 255
    
    # Also detect areas where green is just higher than average
    green_enhanced = (g > np.mean([r, b], axis=0) + 10) & (g > 30)#this line is to detect green areas that are not very bright but still greener than the other colors
    green_enhanced_mask = green_enhanced.astype(np.uint8) * 255 #this line converts the boolean array to a binary mask
    
    # Combine all green detections
    combined_green = cv2.bitwise_or(green_mask, green_rgb_mask) #from above conversion, it combines all green detections
    combined_green = cv2.bitwise_or(combined_green, green_enhanced_mask) #now combines with enhanced mask
    
    return combined_green


def detect_soil_areas(image_rgb, hsv):
    """Detect brown/soil areas with enhanced sensitivity for smaller fields."""
    # Expanded brown/soil color ranges
    lower_brown1 = np.array([8, 40, 15])   # More inclusive
    upper_brown1 = np.array([30, 255, 220])
    
    # Additional brown range for different soil types
    lower_brown2 = np.array([0, 30, 30])
    upper_brown2 = np.array([15, 200, 180])
    
    brown_mask1 = cv2.inRange(hsv, lower_brown1, upper_brown1)
    brown_mask2 = cv2.inRange(hsv, lower_brown2, upper_brown2)
    brown_mask = cv2.bitwise_or(brown_mask1, brown_mask2)
    
    # Enhanced soil detection using RGB ratios
    r, g, b = cv2.split(image_rgb)
    
    # Soil typically has similar R and G values, lower B (more sensitive)
    soil_condition = (
        (np.abs(r.astype(int) - g.astype(int)) < 40) &  # R and G similar (relaxed)
        (r > b) &  # R > B
        (g > b) &  # G > B
        (r > 40) & (g > 40)  # Lower threshold for darker soils
    )
    
    # Additional condition for lighter soils
    light_soil = (
        (r > 80) & (g > 80) & (b > 60) &  # Light colored
        (r > b) & (g > b) &  # Warm tones
        (np.abs(r.astype(int) - g.astype(int)) < 30)  # Similar R and G
    )
    
    soil_rgb_mask = (soil_condition | light_soil).astype(np.uint8) * 255
    
    # Combine all soil detections
    combined_soil = cv2.bitwise_or(brown_mask, soil_rgb_mask)
    
    return combined_soil


def detect_yellow_fields(image_rgb, hsv):
    """Detect yellow/golden crop areas (wheat, corn, etc.)."""
    # Yellow/golden color range in HSV
    lower_yellow = np.array([15, 30, 50])
    upper_yellow = np.array([35, 255, 255])
    
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
    
    # Additional yellow detection using RGB
    r, g, b = cv2.split(image_rgb)
    
    # Yellow has high R and G, lower B
    yellow_condition = (
        (r > 100) & (g > 100) & (b < 150) &  # High R,G, lower B
        (r > b + 20) & (g > b + 20) &  # R,G significantly > B
        (np.abs(r.astype(int) - g.astype(int)) < 50)  # R and G similar
    )
    
    yellow_rgb_mask = yellow_condition.astype(np.uint8) * 255
    
    # Combine yellow detections
    combined_yellow = cv2.bitwise_or(yellow_mask, yellow_rgb_mask)
    
    return combined_yellow


def detect_light_fields(image_rgb, hsv):
    """Detect light-colored fields (harvested, dry crops, etc.)."""
    # Light/beige color range in HSV
    lower_light = np.array([0, 0, 120])    # Low saturation, high value
    upper_light = np.array([30, 80, 255])
    
    light_mask = cv2.inRange(hsv, lower_light, upper_light)
    
    # Additional light field detection using RGB
    r, g, b = cv2.split(image_rgb)
    
    # Light fields are generally bright with similar RGB values
    light_condition = (
        (r > 120) & (g > 120) & (b > 100) &  # Generally bright
        (np.abs(r.astype(int) - g.astype(int)) < 40) &  # R and G similar
        (np.abs(r.astype(int) - b.astype(int)) < 60) &  # R and B somewhat similar
        (np.abs(g.astype(int) - b.astype(int)) < 60)    # G and B somewhat similar
    )
    
    light_rgb_mask = light_condition.astype(np.uint8) * 255
    
    # Combine light detections
    combined_light = cv2.bitwise_or(light_mask, light_rgb_mask)
    
    return combined_light


def create_annotated_visualization(image, contours, mask):
    """Create the final annotated image with field outlines."""
    # Output directory
    output_dir = "output/annotated"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create annotated version
    annotated = image.copy()
    
    # Field colors
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
        (0, 255, 255), (255, 128, 0), (128, 255, 0), (0, 128, 255), (255, 0, 128),
        (128, 0, 255), (255, 128, 128), (128, 255, 128), (128, 128, 255), (200, 200, 0)
    ]
    
    print(f"   Drawing {len(contours)} field annotations...")
    
    # Calculate approximate areas (in pixels, converted to relative units)
    pixel_to_area_factor = 0.1  # Approximate conversion factor
    
    field_areas = []
    
    for i, contour in enumerate(contours):
        color = colors[i % len(colors)]
        
        # Draw contour outline
        cv2.drawContours(annotated, [contour], -1, color, 3)
        
        # Fill with transparency
        overlay = annotated.copy()
        cv2.fillPoly(overlay, [contour], color)
        annotated = cv2.addWeighted(annotated, 0.8, overlay, 0.2, 0)
        
        # Calculate area
        area_pixels = cv2.contourArea(contour)
        area_units = area_pixels * pixel_to_area_factor
        field_areas.append(area_units)
        
        # Add text label
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Create label
            label = f"A{i+1}: {area_units:.1f}u"
            
            # Draw text background
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            (text_width, text_height), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Background rectangle
            cv2.rectangle(annotated, 
                         (cx - text_width//2 - 5, cy - text_height//2 - 5),
                         (cx + text_width//2 + 5, cy + text_height//2 + 5),
                         (255, 255, 255), -1)
            cv2.rectangle(annotated, 
                         (cx - text_width//2 - 5, cy - text_height//2 - 5),
                         (cx + text_width//2 + 5, cy + text_height//2 + 5),
                         (0, 0, 0), 2)
            
            # Text
            cv2.putText(annotated, label, (cx - text_width//2, cy + text_height//2), 
                       font, font_scale, (0, 0, 0), thickness)
    
    # Add summary to image
    add_summary_to_blog_image(annotated, len(contours), field_areas)
    
    # Save annotated image
    output_path = os.path.join(output_dir, "blog_annotated_fields.png")
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, annotated_bgr)
    
    print(f"   Annotated blog image saved: {output_path}")
    return output_path


def add_summary_to_blog_image(image, num_fields, areas):
    """Add summary statistics to the blog image."""
    if not areas:
        return
    
    total_area = sum(areas)
    avg_area = total_area / len(areas) if areas else 0
    
    # Summary text
    lines = [
        "FIELD DETECTION ANALYSIS",
        f"Areas Detected: {num_fields}",
        f"Total Area: {total_area:.1f} units",
        f"Average Size: {avg_area:.1f} units"
    ]
    
    # Position
    x, y = 20, 30
    line_height = 25
    
    # Background
    max_width = 300
    total_height = len(lines) * line_height + 10
    
    overlay = image.copy()
    cv2.rectangle(overlay, (x-10, y-20), (x+max_width, y+total_height), (0, 0, 0), -1)
    image[:] = cv2.addWeighted(image, 0.8, overlay, 0.2, 0)
    cv2.rectangle(image, (x-10, y-20), (x+max_width, y+total_height), (255, 255, 255), 2)
    
    # Text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    
    for i, line in enumerate(lines):
        y_pos = y + i * line_height
        color = (255, 255, 0) if i == 0 else (255, 255, 255)  # Yellow title, white text
        cv2.putText(image, line, (x, y_pos), font, font_scale, color, thickness)


def create_analysis_plots(image_rgb, hsv, green_mask, soil_mask, yellow_mask, light_mask, combined_mask, contours):
    """Create comprehensive analysis plots showing all detection types."""
    output_dir = "output/annotated"
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    
    # Original image
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].set_title("Original Blog Image")
    axes[0, 0].axis('off')
    
    # HSV visualization
    axes[0, 1].imshow(hsv)
    axes[0, 1].set_title("HSV Color Space")
    axes[0, 1].axis('off')
    
    # Green areas detection
    axes[0, 2].imshow(green_mask, cmap='Greens')
    axes[0, 2].set_title("Green Vegetation Areas")
    axes[0, 2].axis('off')
    
    # Soil areas detection
    axes[1, 0].imshow(soil_mask, cmap='YlOrBr')
    axes[1, 0].set_title("Soil/Brown Areas")
    axes[1, 0].axis('off')
    
    # Yellow fields detection
    axes[1, 1].imshow(yellow_mask, cmap='YlOrRd')
    axes[1, 1].set_title("Yellow/Golden Crops")
    axes[1, 1].axis('off')
    
    # Light fields detection
    axes[1, 2].imshow(light_mask, cmap='Greys')
    axes[1, 2].set_title("Light/Harvested Fields")
    axes[1, 2].axis('off')
    
    # Combined mask
    axes[2, 0].imshow(combined_mask, cmap='viridis')
    axes[2, 0].set_title("Combined All Field Types")
    axes[2, 0].axis('off')
    
    # Final result with contours
    result_image = image_rgb.copy()
    colors_rgb = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
        (0, 255, 255), (255, 128, 0), (128, 255, 0), (0, 128, 255), (255, 0, 128),
        (128, 0, 255), (255, 128, 128), (128, 255, 128), (128, 128, 255), (200, 200, 0)
    ]
    
    for i, contour in enumerate(contours):
        color = colors_rgb[i % len(colors_rgb)]
        cv2.drawContours(result_image, [contour], -1, color, 2)
    
    axes[2, 1].imshow(result_image)
    axes[2, 1].set_title(f"Detected Fields ({len(contours)} areas)")
    axes[2, 1].axis('off')
    
    # Detection statistics
    axes[2, 2].axis('off')
    stats_text = f"""
DETECTION STATISTICS:

Total Fields: {len(contours)}
Green Areas: {np.sum(green_mask > 0)} pixels
Soil Areas: {np.sum(soil_mask > 0)} pixels  
Yellow Areas: {np.sum(yellow_mask > 0)} pixels
Light Areas: {np.sum(light_mask > 0)} pixels
Combined: {np.sum(combined_mask > 0)} pixels

Detection Coverage: 
{(np.sum(combined_mask > 0) / combined_mask.size * 100):.1f}% of image
"""
    axes[2, 2].text(0.1, 0.9, stats_text, transform=axes[2, 2].transAxes, 
                    fontsize=10, verticalalignment='top', fontfamily='monospace')
    axes[2, 2].set_title("Detection Statistics")
    
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, "blog_field_analysis.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   Enhanced analysis plots saved: {output_path}")
    return output_path


if __name__ == "__main__":
    success = annotate_blog_image()
    if success:
        print("\\n Blog image annotation completed")
        print("Check the 'output/annotated/' folder")
    else:
        print("\\n Blog image annotation failed.")