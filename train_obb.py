#!/usr/bin/env python3
"""
Train Oriented Bounding Box (OBB) YOLO model on wire detection dataset.

This script fine-tunes a YOLOv8-OBB model on the wire detection dataset
with comprehensive data augmentations for improved generalization.
"""

import argparse
import os
from pathlib import Path

try:
    import yaml
except ImportError:
    print("Error: pyyaml package not found. Install it with: pip install pyyaml")
    exit(1)

try:
    from ultralytics import YOLO
    from ultralytics.utils import callbacks
except ImportError:
    print("Error: ultralytics package not found. Install it with: pip install ultralytics")
    exit(1)


def load_config(config_path: str) -> dict:
    """
    Load training configuration from YAML file.
    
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


def save_training_batch_images(trainer):
    """
    Custom callback to save training batch images at the end of each epoch.
    This ensures training batch images are saved for every epoch, not just the first few iterations.
    """
    if not trainer.args.plots:
        return
    
    # Get a batch from the training loader
    try:
        # Create a new iterator to get a fresh batch
        batch_iter = iter(trainer.train_loader)
        batch = next(batch_iter)
        # Calculate a unique iteration number for this epoch
        # Use epoch * 10000 to ensure uniqueness and avoid conflicts with default plot_idx
        ni = (trainer.epoch + 1) * 10000
        # Save the training batch images
        trainer.plot_training_samples(batch, ni)
    except (StopIteration, AttributeError, Exception) as e:
        # If there's an error (e.g., loader exhausted, trainer not ready), just continue
        # Don't break training if image saving fails
        pass


def train_obb_yolo(config: dict):
    """
    Fine-tune Oriented Bounding Box YOLO model on wire detection dataset.
    
    Args:
        config: Configuration dictionary containing all training parameters
    """
    # Extract all parameters from config
    dataset_yaml = config['dataset']['path']
    pretrained_model = config['model']['pretrained']
    epochs = config['training']['epochs']
    imgsz = config['training']['imgsz']
    batch = config['training']['batch']
    device = config['training']['device']
    project = config['project']['project_dir']
    name = config['project']['name']
    patience = config['control']['patience']
    save_period = config['control']['save_period']
    lr0 = config['optimizer']['lr0']
    weight_decay = config['optimizer']['weight_decay']
    # Validate dataset file exists
    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(f"Dataset YAML file not found: {dataset_yaml}")
    
    # Validate dataset.yaml has correct class configuration
    with open(dataset_yaml, 'r') as f:
        yaml_content = f.read()
        if 'wire' not in yaml_content.lower():
            print("Warning: 'wire' class not found in dataset.yaml. Make sure your dataset.yaml includes:")
            print("  nc: 1")
            print("  names:")
            print("    0: wire")
    
    # Initialize OBB model
    print(f"Initializing YOLO OBB model: {pretrained_model}")
    model = YOLO(pretrained_model)
    
    # Verify it's an OBB model
    if not hasattr(model, 'task') or model.task != 'obb':
        print(f"Warning: Model {pretrained_model} may not be an OBB model. Using task='obb'")
    
    # Add custom callback to save training batch images each epoch
    if config['control'].get('save_batch_images_per_epoch', True):
        model.add_callback("on_train_epoch_end", save_training_batch_images)
    
    # Train the model with comprehensive augmentations
    print(f"\nStarting OBB training...")
    print(f"Dataset: {dataset_yaml}")
    print(f"Model: {pretrained_model}")
    print(f"Epochs: {epochs}")
    print(f"Image size: {imgsz}")
    print(f"Batch size: {batch}")
    print(f"Device: {device}")
    print(f"Learning rate: {lr0}")
    
    # Build training parameters from config
    train_params = {
        'data': dataset_yaml,
        'task': config['model']['task'],
        'epochs': epochs,
        'imgsz': imgsz,
        'batch': batch,
        'device': device,
        'project': project,
        'name': name,
        'patience': patience,
        'save_period': save_period,
        'plots': config['control']['plots'],
        'val': config['control']['val'],
        'close_mosaic': config['control'].get('close_mosaic', 10),  # Disable mosaic in last N epochs
        
        # Optimizer settings
        'optimizer': config['optimizer']['optimizer'],
        'lr0': lr0,
        'lrf': config['optimizer']['lrf'],
        'momentum': config['optimizer']['momentum'],
        'weight_decay': weight_decay,
        'warmup_epochs': config['optimizer']['warmup_epochs'],
        'warmup_momentum': config['optimizer']['warmup_momentum'],
        'warmup_bias_lr': config['optimizer']['warmup_bias_lr'],
        
        # Loss weights
        'box': config['loss']['box'],
        'cls': config['loss']['cls'],
        'dfl': config['loss']['dfl'],
        
        # Data augmentation - Geometric transformations
        'degrees': config['augmentation_geometric']['degrees'],
        'translate': config['augmentation_geometric']['translate'],
        'scale': config['augmentation_geometric']['scale'],
        'shear': config['augmentation_geometric']['shear'],
        'fliplr': config['augmentation_geometric']['fliplr'],
        'mosaic': config['augmentation_geometric'].get('mosaic', 0.0),  # Mosaic augmentation probability
        
        # Data augmentation - Color/HSV transformations
        'hsv_h': config['augmentation_color']['hsv_h'],
        'hsv_s': config['augmentation_color']['hsv_s'],
        'hsv_v': config['augmentation_color']['hsv_v'],
        
        # Additional training parameters
        'nbs': 64,  # Nominal batch size
        'augment': config['advanced']['augment'],
        'rect': config['advanced']['rect'],
        'cos_lr': config['advanced']['cos_lr'],
        'resume': config['control']['resume'],
        'amp': config['advanced']['amp'],
        'fraction': config['control']['fraction'],
        'profile': config['advanced']['profile'],
        'freeze': config['advanced']['freeze'],
        'multi_scale': config['advanced']['multi_scale'],
        'seed': config['training']['seed'],
        'deterministic': config['training']['deterministic'],
        'workers': config['training']['workers'],
        'exist_ok': config['project']['exist_ok'],
        'pretrained': config['advanced']['pretrained'],
        'verbose': config['advanced']['verbose'],
        'erasing': config['advanced'].get('erasing', 0.0),  # Random erasing probability
    }
    
    results = model.train(**train_params)
    
    print(f"\n✓ Training complete!")
    print(f"✓ Results saved to: {os.path.join(project, name)}")
    
    # Print best results
    if hasattr(results, 'results_dict'):
        print(f"\nBest Results:")
        for key, value in results.results_dict.items():
            print(f"  {key}: {value}")
    
    return model, results


def validate_obb_model(model_path: str, config: dict):
    """
    Validate a trained OBB YOLO model.
    
    Args:
        model_path: Path to trained model weights
        config: Configuration dictionary
    """
    dataset_yaml = config['dataset']['path']
    imgsz = config['training']['imgsz']
    
    print(f"Loading OBB model from: {model_path}")
    model = YOLO(model_path)
    
    print(f"Validating on dataset: {dataset_yaml}")
    results = model.val(data=dataset_yaml, imgsz=imgsz, task='obb')
    
    print(f"\n✓ Validation complete!")
    return results


def main():
    config_path = 'config/train_config.yaml'
    # Load configuration from YAML file
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    print(f"Loading configuration from: {config_path}")
    config = load_config(config_path)
    
    # Validate required config sections exist
    required_sections = ['dataset', 'model', 'training', 'project', 'control', 'optimizer', 
                        'loss', 'augmentation_geometric', 'augmentation_color', 
                        'advanced']
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required configuration section: {section}")
    
    train_obb_yolo(config)


if __name__ == '__main__':
    main()

