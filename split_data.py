#!/usr/bin/env python3
"""
Split raw data folders into train/val/test sets for YOLO training.

This script reads a configuration file to determine which folders to include
and how to split them into train/val/test sets, creating a YOLO-compatible dataset structure.
"""

import os
import yaml
import shutil
import argparse
import random
from pathlib import Path
from typing import List, Tuple, Dict
from collections import defaultdict


def load_split_config(config_path: str) -> dict:
    """
    Load data splitting configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
    
    Returns:
        Dictionary containing configuration parameters
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def find_image_label_pairs(data_path: str, 
                          yolo_folder: str,
                          structure: dict) -> List[Tuple[str, str]]:
    """
    Find all image-label pairs from all sequences in the data path.
    Each sequence should have a yolo_folder containing images and labels subfolders.
    
    Args:
        data_path: Root path containing multiple sequence folders
        yolo_folder: Name of the folder within each sequence containing YOLO data
        structure: Dictionary with structure configuration
    
    Returns:
        List of tuples (image_path, label_path)
    """
    image_extensions = set(structure.get('image_extensions', ['.jpg', '.jpeg', '.png', '.bmp']))
    label_extension = structure.get('label_extension', '.txt')
    images_subfolder = structure.get('images_subfolder', 'images')
    labels_subfolder = structure.get('labels_subfolder', 'labels')
    
    pairs = []
    
    # Find all sequence directories in the root path
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data path not found: {data_path}")
    
    sequences = []
    for item in os.listdir(data_path):
        item_path = os.path.join(data_path, item)
        if os.path.isdir(item_path):
            sequences.append(item)
    
    if len(sequences) == 0:
        print(f"Warning: No sequence folders found in {data_path}")
        return pairs
    
    print(f"Found {len(sequences)} sequence(s) to process")
    
    for sequence in sequences:
        sequence_path = os.path.join(data_path, sequence)
        yolo_folder_path = os.path.join(sequence_path, yolo_folder)
        
        if not os.path.exists(yolo_folder_path):
            print(f"Warning: YOLO folder not found in sequence {sequence}: {yolo_folder_path}")
            continue
        
        print(f"Processing sequence: {sequence}")
        
        # Determine image and label directories within the yolo_folder
        if images_subfolder:
            images_dir = os.path.join(yolo_folder_path, images_subfolder)
        else:
            images_dir = yolo_folder_path
        
        if labels_subfolder:
            labels_dir = os.path.join(yolo_folder_path, labels_subfolder)
        else:
            labels_dir = yolo_folder_path
        
        # Find all images
        image_files = {}
        if os.path.exists(images_dir):
            for file in os.listdir(images_dir):
                file_path = os.path.join(images_dir, file)
                if os.path.isfile(file_path):
                    ext = os.path.splitext(file)[1].lower()
                    if ext in image_extensions:
                        base_name = os.path.splitext(file)[0]
                        image_files[base_name] = file_path
        
        # Find corresponding labels
        sequence_pairs = 0
        if os.path.exists(labels_dir):
            for file in os.listdir(labels_dir):
                file_path = os.path.join(labels_dir, file)
                if os.path.isfile(file_path) and file.endswith(label_extension):
                    base_name = os.path.splitext(file)[0]
                    if base_name in image_files:
                        pairs.append((image_files[base_name], file_path))
                        del image_files[base_name]
                        sequence_pairs += 1
        
        # Add images without labels (empty annotations)
        for image_path in image_files.values():
            pairs.append((image_path, None))
            sequence_pairs += 1
        
        print(f"  Found {sequence_pairs} image-label pairs in {sequence}")
    
    return pairs


def split_pairs(pairs: List[Tuple[str, str]], 
                train_ratio: float,
                val_ratio: float,
                test_ratio: float,
                seed: int = 42) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Split image-label pairs into train/val/test sets.
    
    Args:
        pairs: List of (image_path, label_path) tuples
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_pairs, val_pairs, test_pairs)
    """
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Shuffle pairs
    random.seed(seed)
    shuffled_pairs = pairs.copy()
    random.shuffle(shuffled_pairs)
    
    # Calculate split indices
    n = len(shuffled_pairs)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    
    train_pairs = shuffled_pairs[:train_end]
    val_pairs = shuffled_pairs[train_end:val_end]
    test_pairs = shuffled_pairs[val_end:]
    
    return train_pairs, val_pairs, test_pairs


def create_yolo_structure(output_dir: str):
    """
    Create YOLO dataset directory structure.
    
    Args:
        output_dir: Root directory for the dataset
    """
    dirs = [
        'train/images',
        'train/labels',
        'val/images',
        'val/labels',
        'test/images',
        'test/labels'
    ]
    
    for dir_path in dirs:
        os.makedirs(os.path.join(output_dir, dir_path), exist_ok=True)


def copy_files(pairs: List[Tuple[str, str]], 
               output_dir: str, 
               split_name: str):
    """
    Copy image and label files to output directory.
    
    Args:
        pairs: List of (image_path, label_path) tuples
        output_dir: Root output directory
        split_name: Split name ('train', 'val', or 'test')
    """
    images_dir = os.path.join(output_dir, split_name, 'images')
    labels_dir = os.path.join(output_dir, split_name, 'labels')
    
    for image_path, label_path in pairs:
        # Copy image
        image_filename = os.path.basename(image_path)
        dest_image = os.path.join(images_dir, image_filename)
        shutil.copy2(image_path, dest_image)
        
        # Copy label if it exists
        if label_path and os.path.exists(label_path):
            label_filename = os.path.basename(label_path)
            dest_label = os.path.join(labels_dir, label_filename)
            shutil.copy2(label_path, dest_label)
        else:
            # Create empty label file
            base_name = os.path.splitext(image_filename)[0]
            label_filename = f"{base_name}.txt"
            dest_label = os.path.join(labels_dir, label_filename)
            with open(dest_label, 'w') as f:
                f.write('')  # Empty label file


def create_data_yaml(output_dir: str, class_name: str = 'wire'):
    """
    Create data.yaml file for YOLO training.
    
    Args:
        output_dir: Root directory for the dataset
        class_name: Class name for the dataset
    """
    yaml_content = f"""# YOLO Dataset Configuration
# Generated by split_data.py

path: {os.path.abspath(output_dir)}  # dataset root dir
train: train/images  # train images (relative to 'path')
val: val/images  # val images (relative to 'path')
test: test/images  # test images (relative to 'path')

# Classes
nc: 1
names:
  0: {class_name}
"""
    
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    return yaml_path


def split_data(config: dict):
    """
    Main function to split data based on configuration.
    
    Args:
        config: Configuration dictionary
    """
    # Extract configuration
    raw_data = config['raw_data']
    split_config = config['split']
    output_config = config['output']
    structure = config['structure']
    
    root_path = raw_data['root_path']
    yolo_folder = raw_data['yolo_folder']
    train_ratio = split_config['train_ratio']
    val_ratio = split_config['val_ratio']
    test_ratio = split_config['test_ratio']
    seed = split_config.get('seed', 42)
    output_dir = output_config['output_dir']
    create_yaml = output_config.get('create_yaml', True)
    class_name = output_config.get('class_name', 'wire')
    
    print("=" * 60)
    print("Data Splitting Utility")
    print("=" * 60)
    print(f"Root path: {root_path}")
    print(f"YOLO folder: {yolo_folder}")
    print(f"Split ratios: Train={train_ratio}, Val={val_ratio}, Test={test_ratio}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)
    
    # Validate root path
    if not os.path.exists(root_path):
        raise FileNotFoundError(f"Root data path not found: {root_path}")
    
    # Find all image-label pairs
    print("\nFinding image-label pairs...")
    pairs = find_image_label_pairs(root_path, yolo_folder, structure)
    
    if len(pairs) == 0:
        raise ValueError("No image-label pairs found. Check your configuration.")
    
    print(f"\nTotal image-label pairs found: {len(pairs)}")
    
    # Split pairs
    print("\nSplitting data...")
    train_pairs, val_pairs, test_pairs = split_pairs(
        pairs, train_ratio, val_ratio, test_ratio, seed
    )
    
    print(f"  Train: {len(train_pairs)} pairs")
    print(f"  Val: {len(val_pairs)} pairs")
    print(f"  Test: {len(test_pairs)} pairs")
    
    # Create output structure
    print(f"\nCreating output structure in: {output_dir}")
    create_yolo_structure(output_dir)
    
    # Copy files
    print("\nCopying files...")
    copy_files(train_pairs, output_dir, 'train')
    print("  ✓ Train files copied")
    copy_files(val_pairs, output_dir, 'val')
    print("  ✓ Val files copied")
    copy_files(test_pairs, output_dir, 'test')
    print("  ✓ Test files copied")
    
    # Create data.yaml
    if create_yaml:
        print("\nCreating data.yaml...")
        yaml_path = create_data_yaml(output_dir, class_name)
        print(f"  ✓ Created: {yaml_path}")
    
    print("\n" + "=" * 60)
    print("✓ Data splitting complete!")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print(f"  Train: {len(train_pairs)} images")
    print(f"  Val: {len(val_pairs)} images")
    print(f"  Test: {len(test_pairs)} images")
    print("=" * 60)


def main():

    config_path = 'config/split_config.yaml'
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    print(f"Loading configuration from: {config_path}")
    config = load_split_config(config_path)
    
    # Validate required sections
    required_sections = ['raw_data', 'split', 'output', 'structure']
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")
    
    # Validate required fields in raw_data
    if 'root_path' not in config['raw_data']:
        raise ValueError("Missing required field 'root_path' in 'raw_data' section")
    if 'yolo_folder' not in config['raw_data']:
        raise ValueError("Missing required field 'yolo_folder' in 'raw_data' section")
    
    # Run splitting
    split_data(config)


if __name__ == '__main__':
    main()

