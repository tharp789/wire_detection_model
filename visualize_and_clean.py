#!/usr/bin/env python3
"""
Visualize YOLO dataset bounding boxes and optionally delete entries.

This script goes through a YOLO dataset folder, displays images with bounding boxes,
and allows you to delete entries by pressing 'd' or skip them by pressing 'n' or space.
"""

import os
import cv2
import numpy as np
import argparse
from pathlib import Path
from typing import List, Tuple, Optional


def parse_yolo_label(label_path: str) -> List[Tuple[int, float, float, float, float, float, float, float, float]]:
    """
    Parse YOLO OBB format label file.
    
    Format: class_id x1 y1 x2 y2 x3 y3 x4 y4 (all normalized 0-1)
    
    Args:
        label_path: Path to label file
    
    Returns:
        List of tuples (class_id, x1, y1, x2, y2, x3, y3, x4, y4)
    """
    annotations = []
    if not os.path.exists(label_path):
        return annotations
    
    with open(label_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) >= 9:
                class_id = int(parts[0])
                x1 = float(parts[1])
                y1 = float(parts[2])
                x2 = float(parts[3])
                y2 = float(parts[4])
                x3 = float(parts[5])
                y3 = float(parts[6])
                x4 = float(parts[7])
                y4 = float(parts[8])
                annotations.append((class_id, x1, y1, x2, y2, x3, y3, x4, y4))
    
    return annotations


def yolo_to_bbox(center_x: float, center_y: float, width: float, height: float,
                 img_width: int, img_height: int) -> Tuple[int, int, int, int]:
    """
    Convert YOLO normalized coordinates to pixel coordinates.
    
    Args:
        center_x: Normalized center x (0-1)
        center_y: Normalized center y (0-1)
        width: Normalized width (0-1)
        height: Normalized height (0-1)
        img_width: Image width in pixels
        img_height: Image height in pixels
    
    Returns:
        Tuple of (x1, y1, x2, y2) in pixel coordinates
    """
    # Convert to pixel coordinates
    cx = center_x * img_width
    cy = center_y * img_height
    w = width * img_width
    h = height * img_height
    
    # Calculate bounding box corners
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x2 = int(cx + w / 2)
    y2 = int(cy + h / 2)
    
    # Clamp to image boundaries
    x1 = max(0, min(x1, img_width - 1))
    y1 = max(0, min(y1, img_height - 1))
    x2 = max(0, min(x2, img_width - 1))
    y2 = max(0, min(y2, img_height - 1))
    
    return (x1, y1, x2, y2)


def draw_bboxes(image: np.ndarray, annotations: List[Tuple[int, float, float, float, float, float, float, float, float]],
                class_names: Optional[dict] = None) -> np.ndarray:
    """
    Draw oriented bounding boxes (OBB) on image.
    
    Args:
        image: Image array (BGR format)
        annotations: List of (class_id, x1, y1, x2, y2, x3, y3, x4, y4) in normalized coordinates
        class_names: Optional dictionary mapping class_id to class name
    
    Returns:
        Image with bounding boxes drawn
    """
    img_height, img_width = image.shape[:2]
    img_copy = image.copy()
    
    # Color palette for different classes
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]
    
    for class_id, x1_norm, y1_norm, x2_norm, y2_norm, x3_norm, y3_norm, x4_norm, y4_norm in annotations:
        # Convert normalized coordinates (0-1) to pixel coordinates
        x1 = int(x1_norm * img_width)
        y1 = int(y1_norm * img_height)
        x2 = int(x2_norm * img_width)
        y2 = int(y2_norm * img_height)
        x3 = int(x3_norm * img_width)
        y3 = int(y3_norm * img_height)
        x4 = int(x4_norm * img_width)
        y4 = int(y4_norm * img_height)
        
        # Clamp to image boundaries
        x1 = max(0, min(x1, img_width - 1))
        y1 = max(0, min(y1, img_height - 1))
        x2 = max(0, min(x2, img_width - 1))
        y2 = max(0, min(y2, img_height - 1))
        x3 = max(0, min(x3, img_width - 1))
        y3 = max(0, min(y3, img_height - 1))
        x4 = max(0, min(x4, img_width - 1))
        y4 = max(0, min(y4, img_height - 1))
        
        # Get color for this class
        color = colors[class_id % len(colors)]
        
        # Create polygon points (4 corners of the oriented bounding box)
        pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32)
        pts = pts.reshape((-1, 1, 2))
        
        # Draw the polygon (oriented bounding box)
        cv2.polylines(img_copy, [pts], True, color, 2)
        
        # Draw class label at the first corner
        if class_names and class_id in class_names:
            label = f"{class_names[class_id]}"
        else:
            label = f"Class {class_id}"
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        
        # Draw label background
        cv2.rectangle(
            img_copy,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        # Draw label text
        cv2.putText(
            img_copy,
            label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
    
    return img_copy


def find_all_images(dataset_root: str) -> List[Tuple[str, str, str]]:
    """
    Find all visualization images in bb_viz folder and map to corresponding images and labels.
    
    Args:
        dataset_root: Root directory of YOLO dataset
    
    Returns:
        List of tuples (viz_path, image_path, label_path)
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    images = []
    
    bb_viz_dir = os.path.join(dataset_root, 'bb_viz')
    images_dir = os.path.join(dataset_root, 'images')
    labels_dir = os.path.join(dataset_root, 'labels')
    
    if not os.path.exists(bb_viz_dir):
        return images

    for filename in os.listdir(bb_viz_dir):
        viz_path = os.path.join(bb_viz_dir, filename)
        if not os.path.isfile(viz_path):
            continue
        
        ext = os.path.splitext(filename)[1].lower()
        if ext not in image_extensions:
            continue
        
        # Find corresponding image and label files
        base_name = os.path.splitext(filename)[0]
        image_path = os.path.join(images_dir, filename)
        label_path = os.path.join(labels_dir, f"{base_name}.txt")
        
        # Check if corresponding image and label exist
        # If either is missing, delete the orphaned bb_viz image
        if not os.path.exists(image_path) or not os.path.exists(label_path):
            print(f"  Cleaning up orphaned visualization: {filename}")
            if not os.path.exists(image_path):
                print(f"    (missing image: {image_path})")
            if not os.path.exists(label_path):
                print(f"    (missing label: {label_path})")
            try:
                os.remove(viz_path)
                print(f"    ✓ Deleted: {viz_path}")
            except Exception as e:
                print(f"    ⚠ Failed to delete: {viz_path} - {e}")
            continue  # Skip this entry
        
        images.append((viz_path, image_path, label_path))
    
    # Sort images by filename for consistent ordering
    images.sort(key=lambda x: os.path.basename(x[0]))
    
    return images


def delete_entry(viz_path: str, image_path: str, label_path: str, dataset_root: str):
    """
    Delete an entry (visualization, image, and label files).
    
    Args:
        viz_path: Path to the visualization image in bb_viz/ folder
        image_path: Path to the image file in images/ folder
        label_path: Path to the label file in labels/ folder
        dataset_root: Root directory of YOLO dataset
    """
    deleted_count = 0
    
    # Delete visualization if exists
    if os.path.exists(viz_path):
        os.remove(viz_path)
        deleted_count += 1
        print(f"  Deleted: {viz_path}")
    
    # Delete image if exists
    if os.path.exists(image_path):
        os.remove(image_path)
        deleted_count += 1
        print(f"  Deleted: {image_path}")
    
    # Delete label if exists
    if os.path.exists(label_path):
        os.remove(label_path)
        print(f"  Deleted: {label_path}")
    
    if deleted_count > 0:
        print(f"  ✓ Deleted entry")
    else:
        print(f"  ⚠ No files found to delete")


def visualize_and_clean(dataset_root: str, class_names: Optional[dict] = None):
    """
    Main function to visualize and clean YOLO dataset.
    
    Args:
        dataset_root: Root directory of YOLO dataset
        class_names: Optional dictionary mapping class_id to class name
    """
    print("=" * 60)
    print("YOLO Dataset Visualizer and Cleaner")
    print("=" * 60)
    print(f"Dataset root: {dataset_root}")
    
    # Find all visualization images and clean up orphaned ones
    print("\nScanning bb_viz folder and cleaning up orphaned visualizations...")
    images = find_all_images(dataset_root)
    
    if len(images) == 0:
        print("No visualization images found in bb_viz folder!")
        return
    
    print(f"Found {len(images)} visualization images")
    print("\nControls:")
    print("  LEFT/RIGHT arrows - Navigate backward/forward")
    print("  'd' or 'D' - Delete this entry")
    print("  'n' or 'N' or SPACE - Skip (keep this entry)")
    print("  'q' or 'Q' or ESC - Quit")
    print("=" * 60)
    
    deleted_count = 0
    kept_count = 0
    idx = 0  # Start at first image (0-indexed)
    
    window_name = "YOLO Dataset Visualizer - Use arrows to navigate, 'd' to delete, 'n' to skip, 'q' to quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    while idx < len(images):
        viz_path, image_path, label_path = images[idx]
        
        # Load original image from images folder
        image = cv2.imread(image_path)
        if image is None:
            print(f"\n[{idx+1}/{len(images)}] Could not load image: {image_path}")
            idx += 1  # Move to next image
            continue
        
        # Load annotations from normalized YOLO labels
        annotations = parse_yolo_label(label_path)
        
        # Draw bounding boxes on the image
        image_with_boxes = draw_bboxes(image, annotations, class_names)
        
        # Resize to 1280x720
        viz_image = cv2.resize(image_with_boxes, (1280, 720))
        
        # Add info text
        info_text = [
            f"Image {idx+1}/{len(images)}",
            f"File: {os.path.basename(image_path)}",
            f"Boxes: {len(annotations)}",
            "",
            "LEFT/RIGHT: Navigate | 'd': DELETE | 'n': SKIP | 'q': QUIT"
        ]
        
        # Draw info overlay
        overlay = viz_image.copy()
        cv2.rectangle(overlay, (10, 10), (450, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, viz_image, 0.3, 0, viz_image)
        
        y_offset = 30
        for line in info_text:
            cv2.putText(
                viz_image,
                line,
                (20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1
            )
            y_offset += 20
        
        # Display visualization image
        cv2.imshow(window_name, viz_image)
        
        # Wait for key press
        key = cv2.waitKey(0)
        key_code = key & 0xFF
        
        # Check for arrow keys
        # Arrow keys can return different values depending on system
        # Common values: Left=81/2, Right=83/3, or extended key codes
        if key == 81 or key == 2 or key_code == 81 or key_code == 2:  # Left arrow
            idx = max(0, idx - 1)  # Go backward, but not below 0
            continue
        elif key == 83 or key == 3 or key_code == 83 or key_code == 3:  # Right arrow
            idx += 1  # Go forward
            continue
        # Also check for extended arrow key codes (some systems)
        elif key == 0x250000 or key == 0x51:  # Left arrow (extended)
            idx = max(0, idx - 1)
            continue
        elif key == 0x270000 or key == 0x53:  # Right arrow (extended)
            idx += 1
            continue
        elif key_code == ord('q') or key_code == ord('Q') or key_code == 27:  # 'q' or ESC
            print("\nQuitting...")
            break
        elif key_code == ord('d') or key_code == ord('D'):
            print(f"\n[{idx+1}/{len(images)}] Deleting: {os.path.basename(image_path)}")
            delete_entry(viz_path, image_path, label_path, dataset_root)
            deleted_count += 1
            idx += 1  # Move to next image after deletion
        elif key_code == ord('n') or key_code == ord('N') or key_code == 32:  # 'n' or SPACE
            print(f"\n[{idx+1}/{len(images)}] Keeping: {os.path.basename(image_path)}")
            kept_count += 1
            idx += 1  # Move to next image
        else:
            # Default to skip on any other key
            print(f"\n[{idx+1}/{len(images)}] Keeping: {os.path.basename(image_path)} (key: {key_code})")
            kept_count += 1
            idx += 1  # Move to next image
    
    cv2.destroyAllWindows()
    
    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Processed: {idx}/{len(images)} images")
    print(f"  Deleted: {deleted_count}")
    print(f"  Kept: {kept_count}")
    print("=" * 60)


def load_class_names(data_yaml_path: Optional[str] = None) -> Optional[dict]:
    """
    Load class names from data.yaml file if available.
    
    Args:
        data_yaml_path: Path to data.yaml file
    
    Returns:
        Dictionary mapping class_id to class name, or None
    """
    if data_yaml_path is None:
        return None
    
    try:
        import yaml
        with open(data_yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        if 'names' in data:
            # Convert to integer keys
            names = {}
            for key, value in data['names'].items():
                names[int(key)] = value
            return names
    except Exception as e:
        print(f"Warning: Could not load class names from {data_yaml_path}: {e}")
    
    return None


def main():
    dataset_root = '/home/tyler/Documents/yolo_wire/raw_data/250815_vtolwire_1/yolo_generation/'
    data_yaml_path = '/home/tyler/Documents/yolo_wire/wire_yolo_trainer/config/data.yaml'

    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    
    # Load class names if data.yaml is provided
    class_names = None
    if data_yaml_path:
        class_names = load_class_names(data_yaml_path)
    
    # Run visualization
    visualize_and_clean(dataset_root, class_names)


if __name__ == '__main__':
    main()