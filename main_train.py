#!/usr/bin/env python3
"""
Main training script for Social Anxiety Detection
Usage: python main_train.py --model ensemble --epochs 50 --batch_size 4
"""

import argparse
import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

def main():
    parser = argparse.ArgumentParser(description='Train Social Anxiety Detection Model')
    parser.add_argument('--model', type=str, default='ensemble', 
                       choices=['fer', 'sehgnn', 'ensemble', 'transformer'],
                       help='Model type to train')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--dataset_root', type=str, default='dataset', help='Path to dataset')
    parser.add_argument('--labels_file', type=str, default='dataset/TestLabels.csv', help='Path to labels file')
    
    args = parser.parse_args()
    
    print("="*60)
    print("SOCIAL ANXIETY DETECTION - TRAINING")
    print("="*60)
    
    # Check if CUDA is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    print(f"Model: {args.model}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Dataset: {args.dataset_root}")
    print(f"Labels: {args.labels_file}")
    
    # Import here to avoid circular imports
    try:
        from utils.data_preprocessing import create_data_loaders
        print("[OK] Data preprocessing module loaded")
    except ImportError as e:
        print(f"[ERROR] Cannot import data preprocessing: {e}")
        print("Please ensure all model files are created first")
        return
    
    try:
        # Create data loaders
        print("\nCreating data loaders...")
        train_loader, val_loader, train_dataset, val_dataset = create_data_loaders(
            dataset_root=args.dataset_root,
            labels_file=args.labels_file,
            batch_size=args.batch_size,
            num_workers=2
        )
        
        print(f"Train samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        
    except Exception as e:
        print(f"[ERROR] Error creating data loaders: {e}")
        print("Please check your dataset structure and labels file")
        print("Expected structure:")
        print("  dataset/")
        print("    Train/")
        print("    Validation/") 
        print("    TestLabels.csv")
        return
    
    # Initialize model
    print(f"\nInitializing {args.model} model...")
    try:
        if args.model == 'fer':
            from models.fer_model import FERModel
            model = FERModel(num_classes=2, backbone='resnet50')
        elif args.model == 'sehgnn':
            from models.sehgnn_model import SeHGNN
            model = SeHGNN(num_classes=2)
        elif args.model == 'ensemble':
            from models.ensemble_model import EnsembleModel
            model = EnsembleModel(num_classes=2)
        elif args.model == 'transformer':
            from models.ensemble_model import TransformerAnxietyModel
            model = TransformerAnxietyModel(num_classes=2)
            
        print(f"[OK] {args.model} model initialized")
        
    except ImportError as e:
        print(f"[ERROR] Cannot import model: {e}")
        print("Please ensure all model files are created first")
        return
    
    # Initialize training components
    import torch.optim as optim
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    try:
        from train import AnxietyDetectionTrainer
        
        # Initialize trainer
        trainer = AnxietyDetectionTrainer(
            model=model,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler
        )
        
        # Train model
        print("\nStarting training...")
        best_accuracy = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.epochs
        )
        
        print(f"\nTraining completed! Best validation accuracy: {best_accuracy:.4f}")
        trainer.plot_training_history()
        
    except ImportError as e:
        print(f"[ERROR] Cannot import trainer: {e}")
        print("Please ensure train.py is created first")
        return

if __name__ == "__main__":
    main()
