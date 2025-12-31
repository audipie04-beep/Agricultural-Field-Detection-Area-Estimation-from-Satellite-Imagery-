import os
import shutil
import pandas as pd
from pathlib import Path
import json
from collections import defaultdict

def consolidate_existing_herb_datasets():
    """
    Consolidate existing herb datasets from E drive into the agricultural field detection project.
    """
    print("Consolidating existing herb datasets...")
    
    # Source and destination paths
    existing_herb_data = Path("E:/Herb_Detection/data/raw")
    consolidated_dir = Path("data/consolidated_herb_dataset")
    
    # Create destination directory
    consolidated_dir.mkdir(parents=True, exist_ok=True)
    
    # Track dataset statistics
    total_images = 0
    categories = defaultdict(int)
    duplicates = defaultdict(list)
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    print(f"Source directory: {existing_herb_data}")
    print(f"Destination directory: {consolidated_dir}")
    
    # Process all subdirectories
    for root, dirs, files in os.walk(existing_herb_data):
        root_path = Path(root)
        category_name = root_path.name
        
        # Skip parent directories and focus on leaf categories
        if category_name not in ['raw', 'processed', 'data', 'indian_medicinal_leaves', 
                                'Indian Medicinal Leaves Image Datasets', 'Medicinal Leaf dataset', 
                                'Medicinal plant dataset', 'sample_herbs']:
            
            image_files = [f for f in files if Path(f).suffix.lower() in image_extensions]
            
            if image_files:
                # Clean category name (remove special characters, standardize)
                clean_category = clean_category_name(category_name)
                
                # Create category directory
                category_dir = consolidated_dir / clean_category
                category_dir.mkdir(exist_ok=True)
                
                # Copy images
                copied_count = 0
                for image_file in image_files:
                    src_path = Path(root) / image_file
                    
                    # Generate unique filename to avoid conflicts
                    base_name = Path(image_file).stem
                    extension = Path(image_file).suffix
                    dest_filename = f"{base_name}_{copied_count:04d}{extension}"
                    dest_path = category_dir / dest_filename
                    
                    try:
                        shutil.copy2(src_path, dest_path)
                        copied_count += 1
                        total_images += 1
                    except Exception as e:
                        print(f"Error copying {src_path}: {e}")
                
                categories[clean_category] += copied_count
                
                if copied_count > 0:
                    print(f"  Processed '{category_name}' -> '{clean_category}': {copied_count} images")
                
                # Track potential duplicates
                if clean_category in duplicates:
                    duplicates[clean_category].append(category_name)
                else:
                    duplicates[clean_category] = [category_name]
    
    # Create summary
    create_consolidation_summary(consolidated_dir, categories, total_images, duplicates)
    
    print(f"\nConsolidation complete!")
    print(f"Total categories: {len(categories)}")
    print(f"Total images: {total_images}")
    print(f"Dataset location: {consolidated_dir}")
    
    return consolidated_dir, categories, total_images

def clean_category_name(category_name):
    """
    Clean and standardize category names.
    """
    # Remove special characters and standardize
    clean_name = category_name.lower()
    
    # Handle common variations
    name_mappings = {
        'aloevera': 'aloe_vera',
        'amruthaballi': 'amrutha_balli',
        'amruta_balli': 'amrutha_balli',
        'citron lime (herelikai)': 'citron_lime',
        'common rue(naagdalli)': 'common_rue',
        'coriender': 'coriander',
        'doddpathre': 'doddapatre',
        'globe amarnath': 'globe_amaranth',
        'kamakasturi': 'kama_kasturi',
        'malabar_nut': 'malabar_nut',
        'malabar_spinach': 'malabar_spinach',
        'palak(spinach)': 'spinach',
        'pomoegranate': 'pomegranate',
        'raddish': 'radish',
        'seethaashoka': 'seetha_ashoka',
        'seethapala': 'seetha_pala',
        'spinach1': 'spinach',
        'curry': 'curry_leaf',
        'gauva': 'guava',
        'lemon_grass': 'lemongrass',
        'nagadali': 'common_rue',
        'nithyapushpa': 'vinca',
        'pappaya': 'papaya',
        'raktachandini': 'rakta_chandini',
        'tulasi': 'tulsi',
        'wood_sorel': 'wood_sorrel'
    }
    
    # Apply mappings
    if clean_name in name_mappings:
        clean_name = name_mappings[clean_name]
    
    # Remove parentheses and special characters
    clean_name = clean_name.replace('(', '').replace(')', '')
    clean_name = clean_name.replace(' ', '_')
    clean_name = clean_name.replace('-', '_')
    
    return clean_name

def create_consolidation_summary(consolidated_dir, categories, total_images, duplicates):
    """
    Create a summary of the consolidation process.
    """
    summary = {
        "consolidation_info": {
            "source": "E:/Herb_Detection/data/raw",
            "destination": str(consolidated_dir),
            "consolidation_date": pd.Timestamp.now().isoformat(),
            "total_categories": len(categories),
            "total_images": total_images
        },
        "categories": dict(categories),
        "category_statistics": {
            "min_images_per_category": min(categories.values()) if categories else 0,
            "max_images_per_category": max(categories.values()) if categories else 0,
            "avg_images_per_category": round(sum(categories.values()) / len(categories), 2) if categories else 0
        },
        "potential_duplicates": {k: v for k, v in duplicates.items() if len(v) > 1}
    }
    
    # Save summary
    summary_file = consolidated_dir / "consolidation_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Create CSV for easy analysis
    df = pd.DataFrame([
        {"category": cat, "image_count": count} 
        for cat, count in categories.items()
    ])
    df = df.sort_values('image_count', ascending=False)
    df.to_csv(consolidated_dir / "category_summary.csv", index=False)
    
    print(f"\nSummary files created:")
    print(f"  - {summary_file}")
    print(f"  - {consolidated_dir / 'category_summary.csv'}")
    
    # Print top categories
    print(f"\nTop 10 categories by image count:")
    for i, (cat, count) in enumerate(sorted(categories.items(), key=lambda x: x[1], reverse=True)[:10]):
        print(f"  {i+1:2d}. {cat}: {count} images")
    
    # Print potential duplicates
    if any(len(v) > 1 for v in duplicates.values()):
        print(f"\nPotential duplicate categories (merged):")
        for clean_name, original_names in duplicates.items():
            if len(original_names) > 1:
                print(f"  '{clean_name}' merged from: {', '.join(original_names)}")
    
    return summary

def create_train_test_split(consolidated_dir, test_ratio=0.2, val_ratio=0.1):
    """
    Create train/validation/test splits for the consolidated dataset.
    """
    import random
    
    print(f"\nCreating train/validation/test splits...")
    print(f"Train: {(1-test_ratio-val_ratio)*100:.1f}%, Val: {val_ratio*100:.1f}%, Test: {test_ratio*100:.1f}%")
    
    # Create split directories
    splits = ['train', 'val', 'test']
    split_dirs = {}
    for split in splits:
        split_dir = consolidated_dir / split
        split_dir.mkdir(exist_ok=True)
        split_dirs[split] = split_dir
    
    # Process each category
    split_summary = {}
    
    for category_dir in consolidated_dir.iterdir():
        if category_dir.is_dir() and category_dir.name not in splits + ['__pycache__']:
            category_name = category_dir.name
            images = list(category_dir.glob('*'))
            images = [img for img in images if img.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}]
            
            if len(images) < 10:  # Skip categories with too few images
                print(f"  Skipping {category_name}: only {len(images)} images")
                continue
            
            # Shuffle images
            random.shuffle(images)
            
            # Calculate split indices
            n_test = max(1, int(len(images) * test_ratio))
            n_val = max(1, int(len(images) * val_ratio))
            n_train = len(images) - n_test - n_val
            
            # Create split
            splits_data = {
                'train': images[:n_train],
                'val': images[n_train:n_train+n_val],
                'test': images[n_train+n_val:]
            }
            
            split_summary[category_name] = {
                'total': len(images),
                'train': len(splits_data['train']),
                'val': len(splits_data['val']),
                'test': len(splits_data['test'])
            }
            
            # Create category directories in each split and copy images
            for split_name, split_images in splits_data.items():
                split_category_dir = split_dirs[split_name] / category_name
                split_category_dir.mkdir(exist_ok=True)
                
                for img in split_images:
                    dest = split_category_dir / img.name
                    shutil.copy2(img, dest)
    
    # Save split summary
    split_summary_file = consolidated_dir / "train_val_test_split_summary.json"
    with open(split_summary_file, 'w') as f:
        json.dump(split_summary, f, indent=2)
    
    print(f"Train/val/test splits created successfully!")
    print(f"Split summary saved to: {split_summary_file}")
    
    return split_summary

if __name__ == "__main__":
    # Check if source exists
    source_path = Path("E:/Herb_Detection/data/raw")
    if not source_path.exists():
        print(f"Error: Source path does not exist: {source_path}")
        print("Please ensure the herb datasets are available on E drive.")
        exit(1)
    
    # Consolidate datasets
    consolidated_dir, categories, total_images = consolidate_existing_herb_datasets()
    
    # Create train/test splits
    if consolidated_dir and len(categories) > 0:
        split_summary = create_train_test_split(consolidated_dir)
        
        print("\n" + "="*70)
        print("HERB DATASET CONSOLIDATION COMPLETE")
        print("="*70)
        print(f"Consolidated dataset location: {consolidated_dir}")
        print(f"Total categories: {len(categories)}")
        print(f"Total images: {total_images}")
        print("Train/Val/Test splits created for machine learning workflows")
        print("Dataset is now ready for integration with agricultural field detection algorithms!")
    else:
        print("Failed to consolidate herb datasets.")