#!/usr/bin/env python3
"""
Test YOLO OBB model predictions on test dataset.

This script loads a trained model and runs predictions on the test dataset,
saving results with visualizations and metrics.
"""

import argparse
import os
from pathlib import Path
import json

try:
    import yaml
except ImportError:
    print("Error: pyyaml package not found. Install it with: pip install pyyaml")
    exit(1)

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not found. Install it with: pip install ultralytics")
    exit(1)


def load_config(config_path: str) -> dict:
    """
    Load dataset configuration from YAML file.
    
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


def test_predictions(
    model_path: str,
    dataset_yaml: str = 'config/data.yaml',
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.7,
    save_dir: str = 'runs/test',
    save_txt: bool = False,
    save_conf: bool = False,
    save_images: bool = True,
    max_det: int = 300,
    device: str = '0'
):
    """
    Test model predictions on test dataset.
    
    Args:
        model_path: Path to trained model weights (.pt file)
        dataset_yaml: Path to dataset.yaml configuration file
        imgsz: Image size for inference
        conf: Confidence threshold for predictions
        iou: IoU threshold for NMS
        save_dir: Directory to save results
        save_txt: Save predictions as text files
        save_conf: Save confidence scores in text files
        save_images: Save images with predictions overlaid
        max_det: Maximum number of detections per image
        device: Device to use ('0' for GPU, 'cpu' for CPU)
    """
    # Validate model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Validate dataset file exists
    if not os.path.exists(dataset_yaml):
        raise FileNotFoundError(f"Dataset YAML file not found: {dataset_yaml}")
    
    # Load dataset config to get test path
    dataset_config = load_config(dataset_yaml)
    dataset_path = dataset_config.get('path', '')
    test_path = dataset_config.get('test', '')
    
    if not test_path:
        print("Warning: No 'test' path found in dataset.yaml. Using validation set instead.")
        test_path = dataset_config.get('val', '')
    
    if not test_path:
        raise ValueError("No test or validation path found in dataset.yaml")
    
    # Construct full test path
    if os.path.isabs(test_path):
        full_test_path = test_path
    else:
        full_test_path = os.path.join(dataset_path, test_path)
    
    if not os.path.exists(full_test_path):
        raise FileNotFoundError(f"Test directory not found: {full_test_path}")
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path).to(device=device)
    
    # Verify it's an OBB model
    if hasattr(model, 'task') and model.task != 'obb':
        print(f"Warning: Model task is '{model.task}', expected 'obb'")
    
    print(f"\nRunning predictions on test dataset...")
    print(f"Test directory: {full_test_path}")
    print(f"Image size: {imgsz}")
    print(f"Confidence threshold: {conf}")
    print(f"IoU threshold: {iou}")
    print(f"Max detections per image: {max_det}")
    print(f"Device: {device}")
    print(f"Save directory: {save_dir}")
    
    # Run predictions
    results = model.predict(
        source=full_test_path,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        save=save_images,
        save_txt=save_txt,
        save_conf=save_conf,
        max_det=max_det,
        device=device,
        project=save_dir,
        name='predictions',
        exist_ok=True,
        task='obb'
    )
    
    print(f"\n✓ Predictions complete!")
    print(f"✓ Results saved to: {os.path.join(save_dir, 'predictions')}")
    
    # Run validation to get metrics
    print(f"\nRunning validation on test dataset...")
    val_results = model.val(
        data=dataset_yaml,
        split='test',
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        device=device,
        save_json=True,
        save_hybrid=False,
        plots=True,
        project=save_dir,
        name='validation',
        exist_ok=True,
        task='obb'
    )
    
    print(f"\n✓ Validation complete!")
    print(f"✓ Validation results saved to: {os.path.join(save_dir, 'validation')}")
    
    # Print metrics
    if hasattr(val_results, 'results_dict'):
        print(f"\n{'='*60}")
        print("Test Dataset Metrics:")
        print(f"{'='*60}")
        for key, value in val_results.results_dict.items():
            if isinstance(value, (int, float)):
                print(f"  {key:30s}: {value:.4f}")
            else:
                print(f"  {key:30s}: {value}")
        print(f"{'='*60}")
    
    # Save summary to JSON
    summary_path = os.path.join(save_dir, 'test_summary.json')
    summary = {
        'model_path': model_path,
        'test_path': full_test_path,
        'config': {
            'imgsz': imgsz,
            'conf': conf,
            'iou': iou,
            'max_det': max_det,
            'device': device
        },
        'metrics': val_results.results_dict if hasattr(val_results, 'results_dict') else {},
        'num_images': len(results) if isinstance(results, list) else 0
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Summary saved to: {summary_path}")
    
    return results, val_results


def main():    
    model_path = 'runs/obb/wire_obb/yolov11n-obb.pt'
    dataset_yaml = 'config/data.yaml'
    imgsz = 640
    conf = 0.25
    iou = 0.7
    test_predictions(
        model_path=model_path,
        dataset_yaml=dataset_yaml,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=300,
        device='0'
    )


if __name__ == '__main__':
    main()

