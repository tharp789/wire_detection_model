# Wire YOLO Trainer

A framework for converting wire line annotations (start/end points) to YOLO format and training YOLO models for wire detection.

## Overview

This framework provides:
- **Data Conversion**: Convert wire line start/end point annotations to YOLO bounding box format
- **Dataset Management**: Automatic train/val/test split and YOLO dataset structure creation
- **Training Pipeline**: Complete YOLO training script with configurable parameters

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have a CUDA-capable GPU for faster training (optional but recommended).

## Usage

### Step 1: Prepare Your Data

Create a JSON annotation file with the following format:

```json
[ 
    {
        "image_path": "path/to/image1.jpg",
        "wires": [
            {
                "start": [x1, y1],
                "end": [x2, y2]
            },
            {
                "start": [x3, y3],
                "end": [x4, y4]
            }
        ]
    },
    {
        "image_path": "path/to/image2.jpg",
        "wires": [
            {
                "start": [x1, y1],
                "end": [x2, y2]
            }
        ]
    }
]
```

Or for a single image:
```json
{
    "image_path": "path/to/image.jpg",
    "wires": [
        {
            "start": [100, 200],
            "end": [500, 300]
        }
    ]
}
```

### Step 2: Convert to YOLO Format

Convert your annotations to YOLO format:

```bash
python convert_to_yolo.py \
    --annotations annotations.json \
    --images /path/to/images \
    --output /path/to/yolo_dataset \
    --wire-thickness 5.0 \
    --train-ratio 0.7 \
    --val-ratio 0.2 \
    --test-ratio 0.1
```

**Arguments:**
- `--annotations`: Path to JSON annotation file
- `--images`: Directory containing source images
- `--output`: Output directory for YOLO dataset
- `--class-id`: Class ID for wire objects (default: 0)
- `--wire-thickness`: Wire thickness in pixels for bounding box (default: 5.0)
- `--train-ratio`: Training set ratio (default: 0.7)
- `--val-ratio`: Validation set ratio (default: 0.2)
- `--test-ratio`: Test set ratio (default: 0.1)

This will create a YOLO dataset structure:
```
yolo_dataset/
├── train/
│   ├── images/
│   └── labels/
├── val/
│   ├── images/
│   └── labels/
├── test/
│   ├── images/
│   └── labels/
└── dataset.yaml
```

### Step 3: Train YOLO Model

Train a YOLO model on your dataset:

```bash
python train.py \
    --dataset /path/to/yolo_dataset/dataset.yaml \
    --model-size n \
    --epochs 100 \
    --batch 16 \
    --device 0
```

**Arguments:**
- `--dataset`: Path to dataset.yaml file
- `--model-size`: Model size: `n` (nano), `s` (small), `m` (medium), `l` (large), `x` (xlarge)
- `--epochs`: Number of training epochs (default: 100)
- `--imgsz`: Image size for training (default: 640)
- `--batch`: Batch size (default: 16)
- `--device`: GPU ID (e.g., 0, 1) or "cpu" (default: 0)
- `--project`: Project directory for results (default: runs/detect)
- `--name`: Experiment name (default: wire_detection)
- `--patience`: Early stopping patience (default: 50)
- `--save-period`: Save checkpoint every N epochs (default: 10)

### Step 4: Validate Model

Validate a trained model:

```bash
python train.py \
    --validate-only /path/to/best.pt \
    --dataset /path/to/yolo_dataset/dataset.yaml
```

## How It Works

### Line to Bounding Box Conversion

The framework converts wire line segments (start/end points) to YOLO bounding boxes by:
1. Creating a bounding box around the line segment with a configurable thickness
2. Normalizing coordinates to [0, 1] range (YOLO format)
3. Formatting as: `class_id center_x center_y width height`

### YOLO Format

Each annotation file (`.txt`) contains one line per wire:
```
0 0.5 0.3 0.2 0.1
```
Where:
- `0` = class ID
- `0.5` = normalized center x
- `0.3` = normalized center y
- `0.2` = normalized width
- `0.1` = normalized height

## Example Workflow

```bash
# 1. Convert annotations
python convert_to_yolo.py \
    --annotations example_annotations.json \
    --images ./images \
    --output ./yolo_dataset

# 2. Train model
python train.py \
    --dataset ./yolo_dataset/dataset.yaml \
    --model-size s \
    --epochs 200 \
    --batch 32 \
    --device 0

# 3. Use trained model (example with ultralytics)
from ultralytics import YOLO
model = YOLO('runs/detect/wire_detection/weights/best.pt')
results = model('path/to/image.jpg')
```

## File Structure

```
wire_yolo_trainer/
├── convert_to_yolo.py  # Main conversion script
├── train.py             # Training script
├── utils.py             # Utility functions
├── requirements.txt     # Dependencies
├── README.md           # This file
└── example_annotations.json  # Example annotation format
```

## Notes

- The wire thickness parameter affects the bounding box size around each line segment
- Adjust `--wire-thickness` based on your wire width in pixels
- For better results, use larger model sizes (`m`, `l`, `x`) if you have sufficient GPU memory
- Training results are saved in the `runs/detect/` directory by default
- The best model weights are saved as `best.pt` in the experiment directory

## Troubleshooting

1. **Out of memory**: Reduce batch size or use a smaller model
2. **Slow training**: Use GPU instead of CPU, or reduce image size
3. **Poor results**: Try increasing wire thickness, using more data, or a larger model

