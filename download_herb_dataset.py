import kagglehub
import os
import shutil
import pandas as pd
from pathlib import Path
import json

def download_and_merge_herb_dataset():
    """
    Download the herb plant classification dataset from Kaggle and merge it into our project structure.
    Also check for existing herb datasets on E drive.
    """
    print("Starting herb plant classification dataset download...")
    
    # Set kagglehub cache to E drive
    os.environ['KAGGLE_CACHE_DIR'] = 'E:/kagglehub_cache'
    print(f"Using cache directory: {os.environ.get('KAGGLE_CACHE_DIR')}")
    
    # Check for existing herb datasets
    existing_herb_data = Path("E:/Herb_Detection/data/raw")
    if existing_herb_data.exists():
        print(f"\nFound existing herb datasets at: {existing_herb_data}")
        analyze_existing_datasets(existing_herb_data)
    
    # Download latest version
    try:
        path = kagglehub.dataset_download("ai4a-lab/herb-plant-classification-dataset")
        print(f"Path to dataset files: {path}")
        
        # Create a dedicated directory for the herb dataset in our project
        herb_data_dir = Path("data/herb_dataset")
        herb_data_dir.mkdir(parents=True, exist_ok=True)
        
        # List contents of downloaded dataset
        dataset_path = Path(path)
        print(f"\nDataset contents:")
        for item in dataset_path.rglob("*"):
            if item.is_file():
                print(f"  {item.relative_to(dataset_path)}")
        
        # Copy dataset files to our project structure
        print(f"\nCopying dataset to: {herb_data_dir}")
        if dataset_path.exists():
            # Copy all files and subdirectories
            for item in dataset_path.iterdir():
                dest = herb_data_dir / item.name
                if item.is_dir():
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(item, dest)
                    print(f"  Copied directory: {item.name}")
                else:
                    shutil.copy2(item, dest)
                    print(f"  Copied file: {item.name}")
        
        # Analyze the dataset structure
        print("\nAnalyzing dataset structure...")
        analyze_herb_dataset(herb_data_dir)
        
        # Create a summary file
        create_dataset_summary(herb_data_dir)
        
        # Merge with existing datasets
        existing_herb_data = Path("E:/Herb_Detection/data/raw")
        merged_dataset_dir = Path("data/merged_herb_dataset")
        
        if existing_herb_data.exists():
            print(f"\nMerging with existing datasets...")
            merged_path = merge_datasets(herb_data_dir, existing_herb_data, merged_dataset_dir)
            create_merged_dataset_summary(merged_path, herb_data_dir, existing_herb_data)
        
        print(f"\nDataset successfully downloaded and merged into: {herb_data_dir}")
        if existing_herb_data.exists():
            print(f"Complete merged dataset available at: {merged_dataset_dir}")
        return herb_data_dir
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

def analyze_existing_datasets(existing_data_path):
    """
    Analyze existing herb datasets on E drive.
    """
    print("\nAnalyzing existing herb datasets...")
    
    total_existing_images = 0
    existing_categories = {}
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    for root, dirs, files in os.walk(existing_data_path):
        root_path = Path(root)
        category_name = root_path.name
        
        # Skip parent directories
        if category_name not in ['raw', 'processed', 'data', 'indian_medicinal_leaves', 
                                'Indian Medicinal Leaves Image Datasets', 'Medicinal Leaf dataset', 
                                'Medicinal plant dataset']:
            image_files = [f for f in files if Path(f).suffix.lower() in image_extensions]
            
            if image_files:
                existing_categories[category_name] = len(image_files)
                total_existing_images += len(image_files)
                print(f"  Existing category '{category_name}': {len(image_files)} images")
    
    print(f"\nExisting Dataset Summary:")
    print(f"  Total existing categories: {len(existing_categories)}")
    print(f"  Total existing images: {total_existing_images}")
    
    return existing_categories, total_existing_images

def analyze_herb_dataset(dataset_dir):
    """
    Analyze the structure and contents of the herb dataset.
    """
    dataset_path = Path(dataset_dir)
    
    # Count files by type
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    total_images = 0
    categories = {}
    
    # Walk through all directories and files
    for root, dirs, files in os.walk(dataset_path):
        root_path = Path(root)
        category_name = root_path.name
        
        if category_name not in ['herb_dataset', dataset_path.name]:
            image_files = [f for f in files if Path(f).suffix.lower() in image_extensions]
            
            if image_files:
                categories[category_name] = len(image_files)
                total_images += len(image_files)
                print(f"  Category '{category_name}': {len(image_files)} images")
    
    print(f"\nDataset Summary:")
    print(f"  Total categories: {len(categories)}")
    print(f"  Total images: {total_images}")
    
    return categories, total_images

def merge_datasets(new_dataset_dir, existing_dataset_dir, merged_output_dir):
    """
    Merge the new downloaded dataset with existing herb datasets.
    """
    print(f"\nMerging datasets into: {merged_output_dir}")
    
    merged_path = Path(merged_output_dir)
    merged_path.mkdir(parents=True, exist_ok=True)
    
    # Copy existing dataset
    if existing_dataset_dir.exists():
        print("Copying existing datasets...")
        for item in existing_dataset_dir.rglob("*"):
            if item.is_file() and item.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}:
                # Create category directory structure
                relative_path = item.relative_to(existing_dataset_dir)
                dest_path = merged_path / relative_path
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest_path)
    
    # Copy new dataset
    if new_dataset_dir and Path(new_dataset_dir).exists():
        print("Copying new downloaded dataset...")
        for item in Path(new_dataset_dir).rglob("*"):
            if item.is_file() and item.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}:
                relative_path = item.relative_to(new_dataset_dir)
                dest_path = merged_path / "kaggle_dataset" / relative_path
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, dest_path)
    
    return merged_path

def create_dataset_summary(dataset_dir):
    """
    Create a JSON summary of the dataset.
    """
    categories, total_images = analyze_herb_dataset(dataset_dir)
    
    summary = {
        "dataset_name": "Herb Plant Classification Dataset",
        "source": "ai4a-lab/herb-plant-classification-dataset",
        "download_date": pd.Timestamp.now().isoformat(),
        "total_categories": len(categories),
        "total_images": total_images,
        "categories": categories,
        "local_path": str(dataset_dir)
    }
    
    summary_file = dataset_dir / "dataset_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Dataset summary saved to: {summary_file}")
    return summary

def create_merged_dataset_summary(merged_path, new_dataset_dir, existing_dataset_dir):
    """
    Create a comprehensive summary of the merged dataset.
    """
    print("\nCreating merged dataset summary...")
    
    # Analyze merged dataset
    categories, total_images = analyze_herb_dataset(merged_path)
    
    # Get existing dataset info
    existing_categories, existing_total = analyze_existing_datasets(existing_dataset_dir)
    
    summary = {
        "merged_dataset_name": "Complete Herb Classification Dataset",
        "sources": [
            "ai4a-lab/herb-plant-classification-dataset (Kaggle)",
            "E:/Herb_Detection/data/raw (Local Indian Medicinal Leaves)"
        ],
        "merge_date": pd.Timestamp.now().isoformat(),
        "total_categories": len(categories),
        "total_images": total_images,
        "existing_dataset_categories": len(existing_categories),
        "existing_dataset_images": existing_total,
        "categories": categories,
        "local_path": str(merged_path)
    }
    
    summary_file = merged_path / "merged_dataset_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Merged dataset summary saved to: {summary_file}")
    return summary

if __name__ == "__main__":
    # Download and merge the herb dataset
    result = download_and_merge_herb_dataset()
    
    if result:
        print("\n" + "="*60)
        print("HERB DATASET INTEGRATION COMPLETE")
        print("="*60)
        print(f"Dataset location: {result}")
        print("The dataset has been successfully integrated into your agricultural field detection project.")
        print("You can now use this herb classification data alongside your field detection algorithms.")
    else:
        print("Failed to download and integrate the herb dataset.")