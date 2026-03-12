#!/usr/bin/env python3
"""
Setup script for Social Anxiety Detection Project
Run this script to set up your project structure and download required models
Windows compatible version without Unicode characters
"""

import os
import urllib.request
import zipfile
import bz2
import shutil
from pathlib import Path

def create_project_structure():
    """Create the required project directory structure"""
    dirs = [
        "models/pretrained",
        "utils",
        "data/processed",
        "data/extracted_features",
        "notebooks",
        "models/checkpoints",
        "results"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_path}")

def download_required_models():
    """Download required pre-trained models"""
    print("Downloading required models...")
    
    # Download dlib face landmarks predictor
    landmarks_url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    landmarks_path = "models/pretrained/shape_predictor_68_face_landmarks.dat.bz2"
    
    if not os.path.exists("models/pretrained/shape_predictor_68_face_landmarks.dat"):
        print("Downloading dlib face landmarks predictor...")
        try:
            urllib.request.urlretrieve(landmarks_url, landmarks_path)
            
            # Extract the .bz2 file
            with bz2.BZ2File(landmarks_path, 'rb') as f_in:
                with open("models/pretrained/shape_predictor_68_face_landmarks.dat", 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            # Remove the compressed file
            os.remove(landmarks_path)
            print("[SUCCESS] Downloaded and extracted dlib face landmarks predictor")
        except Exception as e:
            print(f"[ERROR] Failed to download dlib predictor: {e}")
            print("Please download manually from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
    else:
        print("[OK] dlib face landmarks predictor already exists")

def create_requirements_file():
    """Create requirements.txt file"""
    requirements = """torch>=1.12.0
torchvision>=0.13.0
torchaudio>=0.12.0
torch-geometric>=2.1.0
opencv-python>=4.6.0
mediapipe>=0.8.10
dlib>=19.24.0
transformers>=4.21.0
scikit-learn>=1.1.0
matplotlib>=3.5.0
seaborn>=0.11.0
pandas>=1.4.0
numpy>=1.21.0
albumentations>=1.2.0
timm>=0.6.0
tqdm>=4.64.0
Pillow>=9.2.0
"""
    
    with open("requirements.txt", "w", encoding='utf-8') as f:
        f.write(requirements)
    print("[OK] Created requirements.txt")

def create_sample_config():
    """Create a sample configuration file"""
    config = """# Configuration for Social Anxiety Detection
# Modify these parameters according to your dataset and requirements

DATASET_CONFIG = {
    'dataset_root': 'dataset',
    'labels_file': 'dataset/TestLabels.csv',
    'batch_size': 4,  # Reduce if facing memory issues
    'num_workers': 2,
    'max_frames': 30,  # Maximum frames to extract per video
    'image_size': 224,
}

TRAINING_CONFIG = {
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-4,
    'patience': 10,  # Early stopping patience
    'model_type': 'ensemble',  # Options: 'fer', 'sehgnn', 'ensemble', 'transformer'
}

MODEL_CONFIG = {
    'fer_backbone': 'resnet50',  # Options: 'resnet50', 'efficientnet', 'vit'
    'hidden_dim': 128,
    'num_classes': 2,  # Binary classification: anxiety vs no anxiety
    'dropout_rate': 0.3,
}
"""
    
    with open("config.py", "w", encoding='utf-8') as f:
        f.write(config)
    print("[OK] Created config.py")

def create_sample_label_format():
    """Create a sample TestLabels.csv format"""
    sample_csv = """video_id,label,anxiety_level
5000951001,1,high
5000951002,0,low
5000951003,1,medium
5000951004,0,low
5000951005,1,high
"""
    
    # Create sample directory structure
    Path("dataset").mkdir(exist_ok=True)
    
    with open("dataset/TestLabels_sample.csv", "w", encoding='utf-8') as f:
        f.write(sample_csv)
    print("[OK] Created sample TestLabels format at dataset/TestLabels_sample.csv")
    print("  Modify this file according to your actual labels")

def create_main_scripts():
    """Create simplified main training and evaluation scripts"""
    
    # Main training script
    main_train = '''#!/usr/bin/env python3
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
        print("\\nCreating data loaders...")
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
    print(f"\\nInitializing {args.model} model...")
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
        print("\\nStarting training...")
        best_accuracy = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.epochs
        )
        
        print(f"\\nTraining completed! Best validation accuracy: {best_accuracy:.4f}")
        trainer.plot_training_history()
        
    except ImportError as e:
        print(f"[ERROR] Cannot import trainer: {e}")
        print("Please ensure train.py is created first")
        return

if __name__ == "__main__":
    main()
'''
    
    with open("main_train.py", "w", encoding='utf-8') as f:
        f.write(main_train)
    
    # Quick start script
    quick_start = '''#!/usr/bin/env python3
"""
Quick start script for testing the setup
This script will verify that all components are working correctly
"""

import torch
import cv2
import numpy as np
from pathlib import Path
import sys

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing imports...")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'), 
        ('cv2', 'OpenCV'),
        ('mediapipe', 'MediaPipe'),
        ('sklearn', 'Scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('albumentations', 'Albumentations'),
        ('timm', 'Timm')
    ]
    
    failed_imports = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  [OK] {name}")
        except ImportError as e:
            print(f"  [FAIL] {name}: {e}")
            failed_imports.append(name)
    
    # Special case for dlib
    try:
        import dlib
        print(f"  [OK] Dlib")
    except ImportError as e:
        print(f"  [FAIL] Dlib: {e}")
        print("    Install with: pip install dlib")
        failed_imports.append('Dlib')
    
    if failed_imports:
        print(f"\\n[ERROR] Failed to import: {', '.join(failed_imports)}")
        print("Install missing packages with: pip install -r requirements.txt")
        return False
    else:
        print("\\n[SUCCESS] All required packages imported successfully")
        return True

def test_cuda():
    """Test CUDA availability"""
    print("\\nTesting CUDA...")
    if torch.cuda.is_available():
        print(f"[OK] CUDA is available - Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return True
    else:
        print("[INFO] CUDA not available - will use CPU (training will be slower)")
        return False

def test_dlib_model():
    """Test if dlib face landmarks predictor is available"""
    print("\\nTesting dlib face landmarks predictor...")
    predictor_path = "models/pretrained/shape_predictor_68_face_landmarks.dat"
    
    if Path(predictor_path).exists():
        try:
            import dlib
            predictor = dlib.shape_predictor(predictor_path)
            print("[OK] dlib face landmarks predictor loaded successfully")
            return True
        except Exception as e:
            print(f"[ERROR] Error loading dlib predictor: {e}")
            return False
    else:
        print(f"[ERROR] dlib predictor not found at {predictor_path}")
        print("  Run the setup script again or download manually")
        return False

def test_dataset_structure():
    """Test dataset structure"""
    print("\\nTesting dataset structure...")
    dataset_root = Path("dataset")
    
    if not dataset_root.exists():
        print("[WARNING] Dataset folder not found")
        print("  Create 'dataset' folder with Train/Validation subdirectories")
        return False
    
    train_dir = dataset_root / "Train"
    val_dir = dataset_root / "Validation"
    labels_file = dataset_root / "TestLabels.csv"
    sample_labels = dataset_root / "TestLabels_sample.csv"
    
    structure_ok = True
    
    if train_dir.exists():
        train_videos = list(train_dir.rglob("*.avi"))
        print(f"[OK] Train directory found ({len(train_videos)} .avi files)")
    else:
        print("[WARNING] Train directory not found")
        structure_ok = False
    
    if val_dir.exists():
        val_videos = list(val_dir.rglob("*.avi"))
        print(f"[OK] Validation directory found ({len(val_videos)} .avi files)")
    else:
        print("[WARNING] Validation directory not found")
        structure_ok = False
    
    if labels_file.exists():
        try:
            import pandas as pd
            df = pd.read_csv(labels_file)
            print(f"[OK] TestLabels.csv found ({len(df)} entries)")
            print(f"  Columns: {list(df.columns)}")
        except Exception as e:
            print(f"[ERROR] Error reading labels file: {e}")
            structure_ok = False
    else:
        print("[WARNING] TestLabels.csv not found")
        if sample_labels.exists():
            print("  See dataset/TestLabels_sample.csv for format example")
        structure_ok = False
    
    return structure_ok

def create_sample_video():
    """Create a sample video for testing"""
    print("\\nCreating sample test video...")
    
    try:
        # Create a simple test video
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter('test_video.avi', fourcc, 20.0, (640, 480))
        
        for i in range(100):  # 5 second video at 20fps
            # Create a simple frame with changing color
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:, :, i % 3] = (i * 2) % 255
            
            # Draw a simple face-like shape
            cv2.circle(frame, (320, 240), 100, (255, 255, 255), 2)  # Face outline
            cv2.circle(frame, (290, 220), 10, (255, 255, 255), -1)  # Left eye
            cv2.circle(frame, (350, 220), 10, (255, 255, 255), -1)  # Right eye
            cv2.ellipse(frame, (320, 270), (30, 15), 0, 0, 180, (255, 255, 255), 2)  # Mouth
            
            out.write(frame)
        
        out.release()
        print("[OK] Created test_video.avi for testing")
        return True
        
    except Exception as e:
        print(f"[ERROR] Failed to create test video: {e}")
        return False

def main():
    print("=" * 70)
    print("SOCIAL ANXIETY DETECTION PROJECT - QUICK START TEST")
    print("=" * 70)
    print()
    
    # Run all tests
    imports_ok = test_imports()
    cuda_ok = test_cuda()
    dlib_ok = test_dlib_model()
    dataset_ok = test_dataset_structure()
    video_ok = create_sample_video()
    
    print("\\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    if imports_ok:
        print("[OK] Package imports")
    else:
        print("[FAIL] Package imports - install missing packages")
    
    if cuda_ok:
        print("[OK] CUDA available")
    else:
        print("[INFO] CUDA not available - CPU training only")
    
    if dlib_ok:
        print("[OK] Dlib face predictor")
    else:
        print("[FAIL] Dlib face predictor - run setup script again")
    
    if dataset_ok:
        print("[OK] Dataset structure")
    else:
        print("[WARNING] Dataset structure incomplete")
    
    if video_ok:
        print("[OK] Video processing test")
    else:
        print("[FAIL] Video processing test")
    
    print("\\n" + "=" * 50)
    
    if imports_ok and dlib_ok:
        print("[SUCCESS] Basic setup is complete!")
        print("\\nNext steps:")
        print("1. Prepare your dataset in the 'dataset' folder")
        print("2. Create/update TestLabels.csv with your labels")
        print("3. Run: python main_train.py --model ensemble --epochs 10")
        
        if not dataset_ok:
            print("\\n[INFO] Your dataset structure should be:")
            print("  dataset/")
            print("    Train/")
            print("      [your .avi files]")
            print("    Validation/")
            print("      [your .avi files]")
            print("    TestLabels.csv")
            
    else:
        print("[ERROR] Setup incomplete - please fix the issues above")
        print("\\nCommon fixes:")
        print("- Run: pip install -r requirements.txt")
        print("- Run: python setup.py (again)")
        print("- Check your Python environment")

if __name__ == "__main__":
    main()
'''
    
    with open("quick_start.py", "w", encoding='utf-8') as f:
        f.write(quick_start)
    
    print("[OK] Created main_train.py and quick_start.py")

def main():
    """Main setup function"""
    print("=== Social Anxiety Detection Project Setup ===\n")
    
    create_project_structure()
    create_requirements_file()
    create_sample_config()
    create_sample_label_format()
    create_main_scripts()
    download_required_models()
    
    print("\n=== Setup Complete! ===")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Test setup: python quick_start.py")
    print("3. Prepare your dataset in the 'dataset' folder")
    print("4. Update TestLabels.csv with your actual labels")
    print("5. Start training: python main_train.py")
    
    print("\nProject structure created:")
    print("├── dataset/                 # Your video dataset goes here")
    print("├── models/                  # Model definitions and checkpoints") 
    print("├── utils/                   # Data processing utilities")
    print("├── requirements.txt         # Python dependencies")
    print("├── config.py               # Configuration settings")
    print("├── main_train.py           # Main training script")
    print("├── quick_start.py          # Setup verification script")
    print("└── train.py                # Training utilities")

if __name__ == "__main__":
    main()