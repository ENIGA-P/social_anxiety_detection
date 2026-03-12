import cv2
import os
import numpy as np
import pandas as pd
from pathlib import Path
import dlib
import face_recognition
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from typing import List, Tuple, Optional

class VideoProcessor:
    def __init__(self):
        # Initialize dlib face detector and predictor
        self.detector = dlib.get_frontal_face_detector()
        
        # Try to load dlib predictor
        predictor_path = 'models/pretrained/shape_predictor_68_face_landmarks.dat'
        if os.path.exists(predictor_path):
            self.predictor = dlib.shape_predictor(predictor_path)
            self.use_dlib = True
            print("[OK] Using dlib for facial landmarks")
        else:
            print("[WARNING] Dlib predictor not found, using face_recognition library")
            self.use_dlib = False
        
        # Backup face detection using OpenCV
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def extract_frames_from_video(self, video_path: str, max_frames: int = 30) -> List[np.ndarray]:
        """Extract frames from video file"""
        if not os.path.exists(video_path):
            print(f"[WARNING] Video file not found: {video_path}")
            return []
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {video_path}")
            return []
        
        frames = []
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if frame_count == 0:
            print(f"[WARNING] Video has no frames: {video_path}")
            cap.release()
            return []
        
        # Sample frames uniformly
        indices = np.linspace(0, frame_count-1, min(max_frames, frame_count), dtype=int)
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(frame)
        
        cap.release()
        return frames

    def detect_face_opencv(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect face using OpenCV Haar cascades"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            # Return the largest face
            largest_face = max(faces, key=lambda x: x[2] * x[3])
            return tuple(largest_face)
        return None

    def detect_face_face_recognition(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect face using face_recognition library"""
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Find face locations
            face_locations = face_recognition.face_locations(rgb_frame)
            
            if face_locations:
                # face_recognition returns (top, right, bottom, left)
                top, right, bottom, left = face_locations[0]
                # Convert to (x, y, w, h) format
                return (left, top, right - left, bottom - top)
        except Exception as e:
            print(f"[WARNING] Face recognition failed: {e}")
        
        return None

    def detect_and_align_face(self, frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Detect and align face in frame"""
        face_coords = None
        landmarks = None
        
        # Try face_recognition first (more accurate)
        face_coords = self.detect_face_face_recognition(frame)
        
        # Fallback to OpenCV
        if face_coords is None:
            face_coords = self.detect_face_opencv(frame)
        
        if face_coords is None:
            return None, None
        
        x, y, w, h = face_coords
        
        # Ensure coordinates are within frame bounds
        h_frame, w_frame = frame.shape[:2]
        x = max(0, min(x, w_frame))
        y = max(0, min(y, h_frame))
        w = min(w, w_frame - x)
        h = min(h, h_frame - y)
        
        if w <= 0 or h <= 0:
            return None, None
        
        # Extract face region with some padding
        padding = 20
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(w_frame, x + w + padding)
        y2 = min(h_frame, y + h + padding)
        
        face_img = frame[y1:y2, x1:x2]
        
        if face_img.size == 0:
            return None, None
        
        # Resize to standard size
        try:
            face_img = cv2.resize(face_img, (224, 224))
        except cv2.error:
            return None, None
        
        # Extract landmarks if dlib is available
        if self.use_dlib:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dlib_rect = dlib.rectangle(x, y, x + w, y + h)
            landmarks_points = self.predictor(gray, dlib_rect)
            
            # Convert to numpy array
            landmarks = np.array([[p.x, p.y] for p in landmarks_points.parts()])
        else:
            # Use face_recognition for basic landmark detection
            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_landmarks = face_recognition.face_landmarks(rgb_frame)
                
                if face_landmarks:
                    # Flatten all landmarks into a single array
                    all_points = []
                    for feature_points in face_landmarks[0].values():
                        all_points.extend(feature_points)
                    
                    landmarks = np.array(all_points)
            except:
                # Create dummy landmarks if detection fails
                landmarks = np.zeros((68, 2))
        
        return face_img, landmarks

    def extract_facial_features(self, landmarks: np.ndarray) -> np.ndarray:
        """Extract geometric features from facial landmarks"""
        if landmarks is None or landmarks.shape[0] < 5:
            return np.zeros(136)  # 68 points * 2 coordinates
        
        # Flatten landmarks
        features = landmarks.flatten()
        
        # Pad or truncate to expected size (136 features for 68 landmarks)
        if len(features) < 136:
            padded_features = np.zeros(136)
            padded_features[:len(features)] = features
            return padded_features
        else:
            return features[:136]

class SocialAnxietyDataset(Dataset):
    def __init__(self, data_dir: str, labels_file: Optional[str] = None, 
                 transform=None, max_frames: int = 30, mode: str = 'train'):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.max_frames = max_frames
        self.mode = mode
        self.video_processor = VideoProcessor()
        
        # Load video paths and labels
        self.video_paths = []
        self.labels = {}
        
        # Load labels from CSV file
        if labels_file and os.path.exists(labels_file):
            try:
                labels_df = pd.read_csv(labels_file)
                print(f"[OK] Loaded labels file with columns: {list(labels_df.columns)}")
                
                # Handle different possible column names
                if 'video_id' in labels_df.columns and 'label' in labels_df.columns:
                    self.labels = dict(zip(labels_df['video_id'].astype(str), labels_df['label']))
                elif 'video_id' in labels_df.columns and 'anxiety_level' in labels_df.columns:
                    # Convert anxiety levels to binary (assuming high/medium = 1, low = 0)
                    binary_labels = labels_df['anxiety_level'].map({
                        'high': 1, 'medium': 1, 'low': 0,
                        'High': 1, 'Medium': 1, 'Low': 0,
                        1: 1, 0: 0
                    }).fillna(0)
                    self.labels = dict(zip(labels_df['video_id'].astype(str), binary_labels))
                else:
                    print(f"[WARNING] Unexpected column names in {labels_file}")
                    print(f"Expected 'video_id' and 'label' or 'anxiety_level'")
                    
            except Exception as e:
                print(f"[ERROR] Error reading labels file: {e}")
        
        # Collect all video files from the specified directory
        if mode == 'train':
            search_dir = self.data_dir / "Train"
        elif mode == 'validation':
            search_dir = self.data_dir / "Validation"
        else:
            search_dir = self.data_dir
        
        if not search_dir.exists():
            print(f"[ERROR] Directory not found: {search_dir}")
            return
        
        # Recursively find all .avi files
        video_files = list(search_dir.rglob("*.avi"))
        print(f"[INFO] Found {len(video_files)} .avi files in {search_dir}")
        
        for video_file in video_files:
            video_id = video_file.stem
            self.video_paths.append((str(video_file), video_id))
        
        print(f"[OK] Dataset created: {len(self.video_paths)} videos in {mode} mode")
        
        # Print label statistics if available
        if self.labels:
            total_videos = len(self.video_paths)
            labeled_videos = sum(1 for _, vid_id in self.video_paths if vid_id in self.labels)
            print(f"[INFO] {labeled_videos}/{total_videos} videos have labels")
            
            if labeled_videos > 0:
                label_counts = pd.Series([self.labels.get(vid_id, 0) for _, vid_id in self.video_paths]).value_counts()
                print(f"[INFO] Label distribution: {dict(label_counts)}")

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path, video_id = self.video_paths[idx]
        
        # Extract frames
        frames = self.video_processor.extract_frames_from_video(video_path, self.max_frames)
        
        # Process frames
        face_images = []
        landmarks_sequence = []
        
        if not frames:
            # Create dummy data if no frames extracted
            dummy_image = torch.zeros((3, 224, 224))
            face_images = [dummy_image] * max(1, self.max_frames // 10)  # At least 1 frame
            landmarks_sequence = [np.zeros(136)] * len(face_images)
        else:
            for frame in frames:
                face_img, landmarks = self.video_processor.detect_and_align_face(frame)
                
                if face_img is not None:
                    # Apply transforms
                    if self.transform:
                        try:
                            if isinstance(self.transform, transforms.Compose):
                                face_img = self.transform(face_img)
                            else:
                                # For albumentations or custom transforms
                                face_img = self.transform(image=face_img)['image']
                                face_img = transforms.ToTensor()(face_img)
                        except Exception as e:
                            # Fallback transformation
                            face_img = transforms.ToTensor()(face_img)
                    else:
                        face_img = transforms.ToTensor()(face_img)
                    
                    face_images.append(face_img)
                    
                    # Extract facial features
                    landmark_features = self.video_processor.extract_facial_features(landmarks)
                    landmarks_sequence.append(landmark_features)
        
        # Ensure we have at least one frame
        if not face_images:
            dummy_image = torch.zeros((3, 224, 224))
            face_images = [dummy_image]
            landmarks_sequence = [np.zeros(136)]
        
        # Convert to tensors and pad/truncate sequences
        max_seq_len = min(self.max_frames, len(face_images))
        
        # Pad or truncate face images
        if len(face_images) < max_seq_len:
            # Pad with last frame
            last_frame = face_images[-1]
            while len(face_images) < max_seq_len:
                face_images.append(last_frame)
        else:
            face_images = face_images[:max_seq_len]
        
        # Pad or truncate landmarks
        if len(landmarks_sequence) < max_seq_len:
            last_landmarks = landmarks_sequence[-1] if landmarks_sequence else np.zeros(136)
            while len(landmarks_sequence) < max_seq_len:
                landmarks_sequence.append(last_landmarks)
        else:
            landmarks_sequence = landmarks_sequence[:max_seq_len]
        
        # Stack tensors
        face_images_tensor = torch.stack(face_images)
        landmarks_tensor = torch.tensor(np.array(landmarks_sequence), dtype=torch.float32)
        
        # Get label
        label = self.labels.get(video_id, 0)  # Default to 0 if no label
        
        return {
            'face_images': face_images_tensor,
            'landmarks': landmarks_tensor,
            'video_id': video_id,
            'label': torch.tensor(int(label), dtype=torch.long)
        }

def get_data_transforms():
    """Get data augmentation transforms"""
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def create_data_loaders(dataset_root: str, labels_file: str, batch_size: int = 8, num_workers: int = 4):
    """Create data loaders for training, validation, and testing"""
    
    train_transform, val_transform = get_data_transforms()
    
    # Create datasets
    train_dataset = SocialAnxietyDataset(
        data_dir=dataset_root,
        labels_file=labels_file,
        transform=train_transform,
        mode='train'
    )
    
    val_dataset = SocialAnxietyDataset(
        data_dir=dataset_root,
        labels_file=labels_file,
        transform=val_transform,
        mode='validation'
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=min(num_workers, 2),  # Limit workers on Windows
        pin_memory=False  # Disable pin_memory on Windows to avoid issues
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(num_workers, 2),
        pin_memory=False
    )
    
    return train_loader, val_loader, train_dataset, val_dataset

# Test function to verify everything works
def test_data_processing(dataset_root: str, labels_file: str):
    """Test the data processing pipeline"""
    print("Testing data processing pipeline...")
    
    try:
        train_loader, val_loader, train_dataset, val_dataset = create_data_loaders(
            dataset_root=dataset_root,
            labels_file=labels_file,
            batch_size=1,
            num_workers=0
        )
        
        print(f"[OK] Created data loaders")
        print(f"Train dataset: {len(train_dataset)} samples")
        print(f"Val dataset: {len(val_dataset)} samples")
        
        # Test loading one batch
        if len(train_dataset) > 0:
            sample_batch = next(iter(train_loader))
            print(f"[OK] Sample batch loaded")
            print(f"Face images shape: {sample_batch['face_images'].shape}")
            print(f"Landmarks shape: {sample_batch['landmarks'].shape}")
            print(f"Labels: {sample_batch['label']}")
            
        return True
        
    except Exception as e:
        print(f"[ERROR] Data processing test failed: {e}")
        return False

if __name__ == "__main__":
    # Test the data processing
    test_data_processing("dataset", "dataset/TestLabels.csv")