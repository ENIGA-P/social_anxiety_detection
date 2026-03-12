#!/usr/bin/env python3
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
        print(f"\n[ERROR] Failed to import: {', '.join(failed_imports)}")
        print("Install missing packages with: pip install -r requirements.txt")
        return False
    else:
        print("\n[SUCCESS] All required packages imported successfully")
        return True

def test_cuda():
    """Test CUDA availability"""
    print("\nTesting CUDA...")
    if torch.cuda.is_available():
        print(f"[OK] CUDA is available - Device: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return True
    else:
        print("[INFO] CUDA not available - will use CPU (training will be slower)")
        return False

def test_dlib_model():
    """Test if dlib face landmarks predictor is available"""
    print("\nTesting dlib face landmarks predictor...")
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
    print("\nTesting dataset structure...")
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
    print("\nCreating sample test video...")
    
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
    
    print("\n" + "=" * 50)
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
    
    print("\n" + "=" * 50)
    
    if imports_ok and dlib_ok:
        print("[SUCCESS] Basic setup is complete!")
        print("\nNext steps:")
        print("1. Prepare your dataset in the 'dataset' folder")
        print("2. Create/update TestLabels.csv with your labels")
        print("3. Run: python main_train.py --model ensemble --epochs 10")
        
        if not dataset_ok:
            print("\n[INFO] Your dataset structure should be:")
            print("  dataset/")
            print("    Train/")
            print("      [your .avi files]")
            print("    Validation/")
            print("      [your .avi files]")
            print("    TestLabels.csv")
            
    else:
        print("[ERROR] Setup incomplete - please fix the issues above")
        print("\nCommon fixes:")
        print("- Run: pip install -r requirements.txt")
        print("- Run: python setup.py (again)")
        print("- Check your Python environment")

if __name__ == "__main__":
    main()
