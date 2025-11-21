#!/usr/bin/env python3
"""
Visualize YOLO training results from results.csv.

This script reads training results and creates comprehensive plots of:
- Training and validation losses
- Metrics (precision, recall, mAP50, mAP50-95)
- Learning rate
"""

import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_results(results_path: str) -> pd.DataFrame:
    """
    Load training results from CSV file.
    
    Args:
        results_path: Path to results.csv file
    
    Returns:
        DataFrame containing training results
    """
    if not os.path.exists(results_path):
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    df = pd.read_csv(results_path)
    return df


def plot_training_results(df: pd.DataFrame, output_dir: str):
    """
    Plot comprehensive training results and save individual graphs for each metric.
    
    Args:
        df: DataFrame containing training results
        output_dir: Directory path to save individual plots
    """
    epochs = df['epoch'].values
    
    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 1. Training Losses
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['train/box_loss'].values, label='Box Loss', linewidth=2, color='blue')
    ax.plot(epochs, df['train/cls_loss'].values, label='Class Loss', linewidth=2, color='green')
    ax.plot(epochs, df['train/dfl_loss'].values, label='DFL Loss', linewidth=2, color='red')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Losses', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'training_losses.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: training_losses.png")
    
    # 2. Validation Losses
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['val/box_loss'].values, label='Box Loss', linewidth=2, color='blue', linestyle='--')
    ax.plot(epochs, df['val/cls_loss'].values, label='Class Loss', linewidth=2, color='green', linestyle='--')
    ax.plot(epochs, df['val/dfl_loss'].values, label='DFL Loss', linewidth=2, color='red', linestyle='--')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Validation Losses', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'validation_losses.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: validation_losses.png")
    
    # 3. Combined Training and Validation Losses
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['train/box_loss'].values, label='Train Box Loss', linewidth=2, color='blue')
    ax.plot(epochs, df['train/cls_loss'].values, label='Train Class Loss', linewidth=2, color='green')
    ax.plot(epochs, df['train/dfl_loss'].values, label='Train DFL Loss', linewidth=2, color='red')
    ax.plot(epochs, df['val/box_loss'].values, label='Val Box Loss', linewidth=2, color='blue', linestyle='--')
    ax.plot(epochs, df['val/cls_loss'].values, label='Val Class Loss', linewidth=2, color='green', linestyle='--')
    ax.plot(epochs, df['val/dfl_loss'].values, label='Val DFL Loss', linewidth=2, color='red', linestyle='--')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training and Validation Losses', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'combined_losses.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: combined_losses.png")
    
    # 4. Precision
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['metrics/precision(B)'].values, label='Precision', linewidth=2, color='blue')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'precision.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: precision.png")
    
    # 5. Recall
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['metrics/recall(B)'].values, label='Recall', linewidth=2, color='green')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Recall', fontsize=12)
    ax.set_title('Recall', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'recall.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: recall.png")
    
    # 6. Precision and Recall Combined
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['metrics/precision(B)'].values, label='Precision', linewidth=2, color='blue')
    ax.plot(epochs, df['metrics/recall(B)'].values, label='Recall', linewidth=2, color='green')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Precision and Recall', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'precision_recall.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: precision_recall.png")
    
    # 7. mAP50
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['metrics/mAP50(B)'].values, label='mAP50', linewidth=2, color='orange')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('mAP50', fontsize=12)
    ax.set_title('mAP50', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'map50.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: map50.png")
    
    # 8. mAP50-95
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['metrics/mAP50-95(B)'].values, label='mAP50-95', linewidth=2, color='red')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('mAP50-95', fontsize=12)
    ax.set_title('mAP50-95', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'map50_95.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: map50_95.png")
    
    # 9. mAP Combined
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['metrics/mAP50(B)'].values, label='mAP50', linewidth=2, color='orange')
    ax.plot(epochs, df['metrics/mAP50-95(B)'].values, label='mAP50-95', linewidth=2, color='red')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('mAP', fontsize=12)
    ax.set_title('Mean Average Precision', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'map_combined.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: map_combined.png")
    
    # 10. Learning Rate
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, df['lr/pg0'].values, label='LR (pg0)', linewidth=2, color='purple')
    if 'lr/pg1' in df.columns and not df['lr/pg1'].isna().all():
        ax.plot(epochs, df['lr/pg1'].values, label='LR (pg1)', linewidth=2, color='cyan', linestyle='--')
    if 'lr/pg2' in df.columns and not df['lr/pg2'].isna().all():
        ax.plot(epochs, df['lr/pg2'].values, label='LR (pg2)', linewidth=2, color='magenta', linestyle=':')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    ax.set_xlim([epochs.min(), epochs.max()])
    plt.tight_layout()
    plt.savefig(output_path / 'learning_rate.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: learning_rate.png")
    
    # 11. All Metrics Combined
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(epochs, df['metrics/precision(B)'].values, label='Precision', linewidth=2, color='blue')
    ax.plot(epochs, df['metrics/recall(B)'].values, label='Recall', linewidth=2, color='green')
    ax.plot(epochs, df['metrics/mAP50(B)'].values, label='mAP50', linewidth=2, color='orange')
    ax.plot(epochs, df['metrics/mAP50-95(B)'].values, label='mAP50-95', linewidth=2, color='red')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('All Metrics', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([epochs.min(), epochs.max()])
    ax.relim()
    ax.autoscale(axis='y')
    plt.tight_layout()
    plt.savefig(output_path / 'all_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: all_metrics.png")


def save_best_metrics(df: pd.DataFrame, output_dir: str):
    """
    Save all best metrics to a single text file.
    
    Args:
        df: DataFrame containing training results
        output_dir: Directory path to save metric file
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Metrics to track (higher is better)
    metrics = {
        'Precision': 'metrics/precision(B)',
        'Recall': 'metrics/recall(B)',
        'mAP50': 'metrics/mAP50(B)',
        'mAP50-95': 'metrics/mAP50-95(B)'
    }
    
    # Losses to track (lower is better)
    losses = {
        'Train Box Loss': 'train/box_loss',
        'Train Class Loss': 'train/cls_loss',
        'Train DFL Loss': 'train/dfl_loss',
        'Val Box Loss': 'val/box_loss',
        'Val Class Loss': 'val/cls_loss',
        'Val DFL Loss': 'val/dfl_loss'
    }
    
    # Write all metrics to a single file
    filename = output_path / 'best_metrics.txt'
    with open(filename, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("BEST TRAINING METRICS\n")
        f.write("=" * 60 + "\n\n")
        
        # Write best metrics (maximum values)
        f.write("METRICS (Higher is Better)\n")
        f.write("-" * 60 + "\n")
        for metric_name, metric_col in metrics.items():
            if metric_col in df.columns:
                values = df[metric_col].values
                best_idx = np.argmax(values)
                best_value = values[best_idx]
                best_epoch = int(df.iloc[best_idx]['epoch'])
                f.write(f"{metric_name:20s}: {best_value:.6f} (Epoch {best_epoch})\n")
        
        f.write("\n")
        
        # Write best losses (minimum values)
        f.write("LOSSES (Lower is Better)\n")
        f.write("-" * 60 + "\n")
        for loss_name, loss_col in losses.items():
            if loss_col in df.columns:
                values = df[loss_col].values
                best_idx = np.argmin(values)
                best_value = values[best_idx]
                best_epoch = int(df.iloc[best_idx]['epoch'])
                f.write(f"{loss_name:20s}: {best_value:.6f} (Epoch {best_epoch})\n")
        
        f.write("\n" + "=" * 60 + "\n")
    
    print(f"✓ Saved: best_metrics.txt")


if __name__ == '__main__':
    output_path = '/home/tyler/Documents/yolo_wire/wire_yolo_trainer/plots/'
    csv_path = '/home/tyler/Documents/yolo_wire/wire_yolo_trainer/runs/obb/wire_obb/results.csv'
    
    df = load_results(str(csv_path))
    
    print(f"Loaded {len(df)} epochs of training data")
    print(f"Epochs: {df['epoch'].min()} to {df['epoch'].max()}")
    
    # Create plots
    plot_training_results(df, str(output_path))
    
    # Save best metrics
    print("\nSaving best metrics...")
    save_best_metrics(df, str(output_path))
    
    print("\n✓ Visualization complete!")

