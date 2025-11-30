#!/usr/bin/env python3
"""
Run YOLO OBB model inference on a video file.

This script loads a trained model and runs predictions on a video,
saving the output video with bounding box visualizations.
"""

import argparse
import os
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not found. Install it with: pip install ultralytics")
    exit(1)


def run_video_inference(
    model_path: str,
    video_path: str,
    output_path: str = None,
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
    device: str = '0',
    save_txt: bool = False,
    save_conf: bool = False,
    show_labels: bool = True,
    show_conf: bool = True,
    line_width: int = 2,
    half: bool = False,
    stream: bool = False
):
    """
    Run model inference on a video file.
    
    Args:
        model_path: Path to trained model weights (.pt file)
        video_path: Path to input video file
        output_path: Path to save output video (default: input_video_name_predictions.mp4)
        imgsz: Image size for inference
        conf: Confidence threshold for predictions
        iou: IoU threshold for NMS
        max_det: Maximum number of detections per frame
        device: Device to use ('0' for GPU, 'cpu' for CPU)
        save_txt: Save predictions as text files per frame
        save_conf: Save confidence scores in text files
        show_labels: Show class labels on predictions
        show_conf: Show confidence scores on predictions
        line_width: Line width for bounding boxes
        half: Use FP16 half-precision inference
        stream: Use streaming mode for large videos (processes frame-by-frame)
    """
    # Validate model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    # Validate video file exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    # Set default output path if not provided
    if output_path is None:
        video_name = Path(video_path).stem
        video_dir = Path(video_path).parent
        output_path = str(video_dir / f"{video_name}_predictions.mp4")
    
    # Create output directory if needed
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    
    # Move model to device
    if device != 'cpu':
        try:
            device_id = int(device)
            model = model.to(device=f'cuda:{device_id}')
        except ValueError:
            model = model.to(device=device)
    else:
        model = model.to(device='cpu')
    
    # Verify it's an OBB model
    if hasattr(model, 'task') and model.task != 'obb':
        print(f"Warning: Model task is '{model.task}', expected 'obb'")
    
    print(f"\nRunning inference on video...")
    print(f"Input video: {video_path}")
    print(f"Output video: {output_path}")
    print(f"Image size: {imgsz}")
    print(f"Confidence threshold: {conf}")
    print(f"IoU threshold: {iou}")
    print(f"Max detections per frame: {max_det}")
    print(f"Device: {device}")
    print(f"Half precision: {half}")
    print(f"Streaming mode: {stream}")
    
    # Run predictions on video with visualization
    # YOLO saves videos to project/name/ directory
    output_name = Path(output_path).stem
    yolo_output_dir = output_dir / output_name
    
    print(f"\nProcessing video frames with visualizations...")
    results = model.predict(
        source=video_path,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        max_det=max_det,
        device=device,
        save=True,  # Save annotated video
        save_txt=save_txt,
        save_conf=save_conf,
        show_labels=show_labels,
        show_conf=show_conf,
        line_width=line_width,
        half=half,
        stream=stream,
        project=str(output_dir),
        name=output_name,
        exist_ok=True,
        task='obb',
        verbose=True
    )
    
    # Find the actual output video file that YOLO created
    # YOLO typically saves as: project/name/video_name.mp4 or project/name/predictions.mp4
    actual_output = None
    
    if yolo_output_dir.exists():
        # Look for video files in the output directory
        video_files = list(yolo_output_dir.glob("*.mp4"))
        if not video_files:
            # Also check for other video formats
            video_files = list(yolo_output_dir.glob("*.avi")) + list(yolo_output_dir.glob("*.mov"))
        
        if video_files:
            # Use the first video file found (should be the only one)
            actual_output = video_files[0]
            print(f"\nYOLO saved video to: {actual_output}")
            
            # Move/rename to the desired output path if different
            if str(actual_output.resolve()) != str(Path(output_path).resolve()):
                print(f"Moving video to: {output_path}")
                # Remove target if it exists
                if Path(output_path).exists():
                    Path(output_path).unlink()
                # Move the file
                actual_output.rename(output_path)
                actual_output = Path(output_path)
        else:
            print(f"\nWarning: No video file found in {yolo_output_dir}")
            print(f"Contents: {list(yolo_output_dir.iterdir())}")
    else:
        print(f"\nWarning: YOLO output directory not found: {yolo_output_dir}")
    
    # If we still don't have the output, check if YOLO saved it directly
    if actual_output is None or not actual_output.exists():
        # Check if output_path already exists (YOLO might have saved it directly)
        if Path(output_path).exists():
            actual_output = Path(output_path)
            print(f"\nFound output video at: {actual_output}")
        else:
            # Last resort: check the project directory
            project_videos = list(output_dir.glob("**/*.mp4"))
            if project_videos:
                actual_output = project_videos[0]
                print(f"\nFound video in project directory: {actual_output}")
                if str(actual_output.resolve()) != str(Path(output_path).resolve()):
                    actual_output.rename(output_path)
                    actual_output = Path(output_path)
    
    print(f"\n✓ Video inference complete!")
    if actual_output and isinstance(actual_output, Path) and actual_output.exists():
        file_size = actual_output.stat().st_size / (1024 * 1024)  # Size in MB
        print(f"✓ Output video saved to: {actual_output}")
        print(f"✓ Video file size: {file_size:.2f} MB")
    else:
        print(f"⚠ Warning: Could not locate output video file")
        print(f"  Expected at: {output_path}")
        if 'yolo_output_dir' in locals():
            print(f"  Check YOLO output directory: {yolo_output_dir}")
    
    # Print summary statistics
    if isinstance(results, list) and len(results) > 0:
        total_frames = len(results)
        print(f"\n{'='*60}")
        print("Inference Summary:")
        print(f"{'='*60}")
        print(f"  Total frames processed: {total_frames}")
        if hasattr(results[0], 'boxes') and results[0].boxes is not None:
            total_detections = sum(len(r.boxes) if r.boxes is not None else 0 for r in results)
            avg_detections = total_detections / total_frames if total_frames > 0 else 0
            print(f"  Total detections: {total_detections}")
            print(f"  Average detections per frame: {avg_detections:.2f}")
        print(f"{'='*60}")
    
    # Return the actual output path (or the requested path if file was moved)
    if actual_output and isinstance(actual_output, Path) and actual_output.exists():
        final_output = str(actual_output)
    else:
        final_output = output_path
    return results, final_output


def main():
    model_path = '/home/tyler/Documents/yolo_wire/wire_yolo_trainer/models/first_best_1115.pt'
    video_path = '/media/tyler/hummingbird/wire_tracking_05-07_40fov/rgb_video.mp4'
    output_path = '/media/tyler/hummingbird/wire_tracking_05-07_40fov/yolo_inference.mp4'
    imgsz = 640
    conf = 0.4
    iou = 0.7
    try:
        run_video_inference(
            model_path=model_path,
            video_path=video_path,
            output_path=output_path,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
        )
    except Exception as e:
        print(f"\nError: {e}")
        exit(1)


if __name__ == '__main__':
    main()

