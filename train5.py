import pandas as pd
import numpy as np
import cv2
import os
from pathlib import Path
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                           roc_auc_score, roc_curve, precision_recall_curve, f1_score,
                           precision_score, recall_score, matthews_corrcoef)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import joblib
import warnings
import logging
from datetime import datetime
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VideoAnxietyPredictor:
    """Enhanced Video-based Anxiety Prediction Pipeline"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = ""
        self.scaler = None
        self.feature_selector = None
        self.feature_names = []
        self.is_trained = False
        
        # Set random seeds for reproducibility
        np.random.seed(random_state)
    
    def extract_video_features(self, video_path):
        """Extract features from video file"""
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                logger.warning(f"Could not open video: {video_path}")
                return None
            
            features = {}
            
            # Basic video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            features['duration'] = duration
            features['fps'] = fps
            features['frame_count'] = frame_count
            features['resolution_ratio'] = width / height if height > 0 else 1
            
            # Sample frames for analysis
            frame_features = []
            sample_interval = max(1, frame_count // 20)  # Sample 20 frames max
            
            frame_idx = 0
            while cap.isOpened() and frame_idx < frame_count:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Extract frame features
                frame_feat = self._extract_frame_features(frame)
                if frame_feat:
                    frame_features.append(frame_feat)
                
                frame_idx += sample_interval
            
            cap.release()
            
            if frame_features:
                # Aggregate frame features
                frame_features = pd.DataFrame(frame_features)
                
                # Statistical aggregations
                for col in frame_features.columns:
                    features[f'{col}_mean'] = frame_features[col].mean()
                    features[f'{col}_std'] = frame_features[col].std()
                    features[f'{col}_min'] = frame_features[col].min()
                    features[f'{col}_max'] = frame_features[col].max()
                    features[f'{col}_range'] = features[f'{col}_max'] - features[f'{col}_min']
                
                # Temporal features
                features['motion_consistency'] = 1.0 / (1.0 + features['optical_flow_std'])
                features['brightness_stability'] = 1.0 / (1.0 + features['brightness_std'])
                features['activity_level'] = features['optical_flow_mean'] * features['edge_density_mean']
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features from {video_path}: {e}")
            return None
    
    def _extract_frame_features(self, frame):
        """Extract features from a single frame"""
        try:
            # Convert to different color spaces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            features = {}
            
            # Basic color statistics
            features['brightness'] = np.mean(gray)
            features['brightness_var'] = np.var(gray)
            features['contrast'] = np.std(gray)
            
            # HSV statistics
            features['hue_mean'] = np.mean(hsv[:,:,0])
            features['saturation_mean'] = np.mean(hsv[:,:,1])
            features['value_mean'] = np.mean(hsv[:,:,2])
            
            # Edge detection
            edges = cv2.Canny(gray, 50, 150)
            features['edge_density'] = np.sum(edges) / (frame.shape[0] * frame.shape[1])
            
            # Texture features using Local Binary Pattern approximation
            features['texture_entropy'] = self._calculate_entropy(gray)
            
            # Simple optical flow approximation (gradient-based)
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            features['optical_flow'] = np.mean(np.sqrt(grad_x**2 + grad_y**2))
            
            # Face detection (simplified)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            features['face_count'] = len(faces)
            features['face_area_ratio'] = 0
            
            if len(faces) > 0:
                total_face_area = sum([w*h for (x,y,w,h) in faces])
                frame_area = frame.shape[0] * frame.shape[1]
                features['face_area_ratio'] = total_face_area / frame_area
            
            return features
            
        except Exception as e:
            logger.warning(f"Error extracting frame features: {e}")
            return {}
    
    def _calculate_entropy(self, image):
        """Calculate entropy of an image"""
        try:
            hist = cv2.calcHist([image], [0], None, [256], [0, 256])
            hist = hist.flatten()
            hist = hist[hist > 0]  # Remove zeros
            prob = hist / hist.sum()
            entropy = -np.sum(prob * np.log2(prob))
            return entropy
        except:
            return 0
    
    def load_video_dataset(self, dataset_folder_path):
        """Load and process video dataset"""
        logger.info("=== Loading Video Dataset ===")
        
        dataset_path = Path(dataset_folder_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset folder not found: {dataset_folder_path}")
        
        # Find all video files
        video_files = []
        for ext in ['*.avi', '*.mp4', '*.mov', '*.mkv']:
            video_files.extend(dataset_path.rglob(ext))
        
        if not video_files:
            raise FileNotFoundError("No video files found in dataset folder")
        
        logger.info(f"Found {len(video_files)} video files")
        
        # Extract features from each video
        dataset = []
        for i, video_path in enumerate(video_files):
            logger.info(f"Processing video {i+1}/{len(video_files)}: {video_path.name}")
            
            features = self.extract_video_features(video_path)
            if features:
                features['ClipID'] = video_path.stem  # Filename without extension
                features['video_path'] = str(video_path)
                dataset.append(features)
        
        if not dataset:
            raise ValueError("No features could be extracted from any video files")
        
        df = pd.DataFrame(dataset)
        logger.info(f"Dataset created with {len(df)} videos and {len(df.columns)-2} features")
        
        # Create synthetic labels based on video characteristics (for demonstration)
        # In real use, you would have ground truth labels
        df = self._create_synthetic_labels(df)
        
        return df
    
    def _create_synthetic_labels(self, df):
        """Create synthetic anxiety labels based on video features"""
        logger.info("Creating synthetic anxiety labels...")
        
        # Create emotional state labels based on video characteristics
        # This is a simplified approach - in reality, you'd have ground truth labels
        
        # Normalize some key features for label creation
        activity_norm = (df['activity_level'] - df['activity_level'].min()) / (df['activity_level'].max() - df['activity_level'].min())
        motion_norm = (df['motion_consistency'] - df['motion_consistency'].min()) / (df['motion_consistency'].max() - df['motion_consistency'].min())
        brightness_norm = (df['brightness_stability'] - df['brightness_stability'].min()) / (df['brightness_stability'].max() - df['brightness_stability'].min())
        
        # Create labels based on heuristics
        # High activity + low motion consistency might indicate anxiety/frustration
        # Low brightness stability might indicate confusion
        # Low activity might indicate boredom
        # High face area + stable motion might indicate engagement
        
        np.random.seed(self.random_state)
        n = len(df)
        
        # Boredom: low activity, stable motion
        boredom_prob = (1 - activity_norm) * motion_norm
        df['Boredom'] = np.random.binomial(3, np.clip(boredom_prob, 0, 1))
        
        # Engagement: moderate to high activity, face present, stable
        engagement_prob = activity_norm * brightness_norm * (df['face_area_ratio'] > 0).astype(float)
        df['Engagement'] = np.random.binomial(3, np.clip(engagement_prob, 0, 1))
        
        # Confusion: unstable brightness, moderate activity
        confusion_prob = (1 - brightness_norm) * (activity_norm > 0.3).astype(float)
        df['Confusion'] = np.random.binomial(3, np.clip(confusion_prob, 0, 1))
        
        # Frustration: high activity, low motion consistency
        frustration_prob = activity_norm * (1 - motion_norm)
        df['Frustration'] = np.random.binomial(3, np.clip(frustration_prob, 0, 1))
        
        # Add some noise and ensure realistic distributions
        for col in ['Boredom', 'Engagement', 'Confusion', 'Frustration']:
            # Add random noise
            noise = np.random.normal(0, 0.5, n)
            df[col] = np.clip(df[col] + noise, 0, 3).round().astype(int)
            
            # Add some missing values (5%)
            mask = np.random.random(n) < 0.05
            df.loc[mask, col] = np.nan
        
        logger.info("Synthetic labels created based on video characteristics")
        return df
    
    def load_file_lists(self, dataset_path):
        """Automatically split videos into train/validation/test sets"""
        dataset_path = Path(dataset_path)
        
        # Find all video files
        video_files = []
        for ext in ['*.avi', '*.mp4', '*.mov', '*.mkv']:
            video_files.extend([f.stem for f in dataset_path.rglob(ext)])
        
        # Sort for consistent splitting
        video_files.sort()
        
        # Split: 70% train, 15% validation, 15% test
        n = len(video_files)
        train_end = int(0.7 * n)
        val_end = int(0.85 * n)
        
        train_files = video_files[:train_end]
        validate_files = video_files[train_end:val_end]
        test_files = video_files[val_end:]
        
        logger.info(f"Data split: {len(train_files)} train, {len(validate_files)} validation, {len(test_files)} test")
        return train_files, validate_files, test_files
    
    def enhanced_feature_engineering(self, df):
        """Feature engineering for video-based data"""
        logger.info("=== Enhanced Feature Engineering ===")
        
        # Original emotional features
        emotion_features = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
        
        # Handle missing values
        for feature in emotion_features:
            missing_count = df[feature].isna().sum()
            if missing_count > 0:
                logger.info(f"  {feature}: {missing_count} missing values")
                median_val = df[feature].median()
                df[feature].fillna(median_val, inplace=True)
        
        # Video-specific feature interactions
        df['Motion_Activity_Ratio'] = df['motion_consistency'] / (df['activity_level'] + 1e-6)
        df['Visual_Stability'] = df['brightness_stability'] * df['motion_consistency']
        df['Face_Engagement_Score'] = df['face_area_ratio'] * df['Engagement']
        df['Anxiety_Motion_Pattern'] = df['optical_flow_std'] * (df['Confusion'] + df['Frustration'])
        
        # Temporal features
        if 'duration' in df.columns:
            df['Frame_Density'] = df['frame_count'] / (df['duration'] + 1e-6)
            df['Duration_Normalized'] = df['duration'] / df['duration'].max()
        
        # Basic emotion interactions (from original code)
        df['Confusion_Frustration_Sum'] = df['Confusion'] + df['Frustration']
        df['Confusion_Frustration_Product'] = df['Confusion'] * df['Frustration']
        df['Total_Negative_Emotion'] = df['Boredom'] + df['Confusion'] + df['Frustration']
        df['Engagement_vs_Negative_Ratio'] = df['Engagement'] / (df['Total_Negative_Emotion'] + 1)
        df['Emotional_Balance'] = df['Engagement'] - df['Total_Negative_Emotion']
        
        # Statistical features on emotions
        emotions_array = df[emotion_features].values
        df['Dominant_Emotion_Value'] = np.max(emotions_array, axis=1)
        df['Dominant_Emotion_Index'] = np.argmax(emotions_array, axis=1)
        df['Emotion_Mean'] = df[emotion_features].mean(axis=1)
        df['Emotion_Variance'] = df[emotion_features].var(axis=1)
        df['Emotion_Range'] = df[emotion_features].max(axis=1) - df[emotion_features].min(axis=1)
        
        # Video-based anxiety indicators
        df['High_Motion_Variance'] = (df['optical_flow_std'] > df['optical_flow_std'].quantile(0.75)).astype(int)
        df['Low_Visual_Stability'] = (df['Visual_Stability'] < df['Visual_Stability'].quantile(0.25)).astype(int)
        df['Rapid_Changes'] = df['High_Motion_Variance'] * df['Low_Visual_Stability']
        
        # Target variable
        df['Anxiety'] = ((df['Confusion'] >= 1) | (df['Frustration'] >= 1)).astype(int)
        
        # Handle any remaining NaN values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col not in ['ClipID'] and df[col].isna().any():
                df[col].fillna(df[col].median(), inplace=True)
        
        # Feature selection - exclude ID, path, and target
        feature_cols = [col for col in df.columns if col not in ['ClipID', 'video_path', 'Anxiety']]
        
        logger.info(f"Feature Engineering Summary:")
        logger.info(f"  - Total features: {len(feature_cols)}")
        logger.info(f"  - Video features: {len([c for c in feature_cols if c not in emotion_features])}")
        logger.info(f"  - Emotion features: {len([c for c in feature_cols if c in emotion_features])}")
        
        # Target distribution
        anxiety_dist = df['Anxiety'].value_counts().to_dict()
        for k, v in anxiety_dist.items():
            logger.info(f"    Anxiety Class {k}: {v} samples ({v/len(df)*100:.1f}%)")
        
        return df, feature_cols
    
    def train_validate_test_split(self, df, train_files, validate_files, test_files):
        """Split data based on file lists"""
        logger.info("=== Data Splitting ===")
        
        train_df = df[df['ClipID'].isin(train_files)].copy()
        validate_df = df[df['ClipID'].isin(validate_files)].copy()
        test_df = df[df['ClipID'].isin(test_files)].copy()
        
        logger.info(f"Data split sizes:")
        logger.info(f"  Training: {len(train_df)} samples")
        logger.info(f"  Validation: {len(validate_df)} samples")  
        logger.info(f"  Test: {len(test_df)} samples")
        
        # Validate splits
        for name, split_df in [('Train', train_df), ('Validation', validate_df), ('Test', test_df)]:
            if len(split_df) == 0:
                logger.warning(f"WARNING: {name} set is empty!")
                continue
            dist = split_df['Anxiety'].value_counts().to_dict()
            logger.info(f"  {name} - Anxiety distribution: {dist}")
        
        return train_df, validate_df, test_df
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train machine learning models"""
        logger.info("=== Model Training ===")
        
        if len(np.unique(y_train)) < 2:
            logger.error("Cannot train - only one class present!")
            return {}
        
        # Cross-validation setup
        min_class_count = min(np.bincount(y_train))
        n_splits = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state) if n_splits >= 2 else None
        
        models = {}
        model_configs = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=self.random_state, class_weight='balanced', n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5],
                    'max_features': ['sqrt', 'log2']
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'learning_rate': [0.05, 0.1, 0.2],
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5, 7]
                }
            },
            'Logistic Regression': {
                'model': LogisticRegression(random_state=self.random_state, class_weight='balanced', max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l2']
                }
            },
            'SVM': {
                'model': SVC(random_state=self.random_state, class_weight='balanced', probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear']
                }
            }
        }
        
        for name, config in model_configs.items():
            logger.info(f"Training {name}...")
            try:
                model = config['model']
                
                if cv is not None:
                    search = GridSearchCV(model, config['params'], cv=cv, scoring='f1', n_jobs=-1)
                    search.fit(X_train, y_train)
                    models[name] = search.best_estimator_
                    logger.info(f"  {name} - Best CV Score: {search.best_score_:.4f}")
                else:
                    model.fit(X_train, y_train)
                    models[name] = model
                
                val_score = models[name].score(X_val, y_val)
                logger.info(f"  {name} - Validation Score: {val_score:.4f}")
                
            except Exception as e:
                logger.error(f"  {name} training failed: {e}")
        
        self.models = models
        return models
    
    def evaluate_models(self, X_val, y_val, X_test, y_test):
        """Evaluate trained models"""
        logger.info("=== Model Evaluation ===")
        
        if not self.models:
            return {}, None, ""
        
        results = {}
        best_score = 0
        best_model = None
        best_model_name = ""
        
        for name, model in self.models.items():
            try:
                y_val_pred = model.predict(X_val)
                y_test_pred = model.predict(X_test)
                
                try:
                    y_val_pred_proba = model.predict_proba(X_val)[:, 1]
                    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
                except:
                    y_val_pred_proba = None
                    y_test_pred_proba = None
                
                # Calculate metrics
                val_f1 = f1_score(y_val, y_val_pred, average='weighted', zero_division=0)
                test_f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
                test_acc = accuracy_score(y_test, y_test_pred)
                
                logger.info(f"{name}:")
                logger.info(f"  Validation F1: {val_f1:.4f}")
                logger.info(f"  Test F1: {test_f1:.4f}, Accuracy: {test_acc:.4f}")
                
                results[name] = {
                    'val_f1': val_f1,
                    'test_f1': test_f1,
                    'test_accuracy': test_acc,
                    'y_test_pred': y_test_pred,
                    'y_test_pred_proba': y_test_pred_proba
                }
                
                if val_f1 > best_score:
                    best_score = val_f1
                    best_model = model
                    best_model_name = name
                    
            except Exception as e:
                logger.error(f"{name} evaluation failed: {e}")
        
        if best_model_name:
            logger.info(f"\nBest Model: {best_model_name} (Val F1: {best_score:.4f})")
        
        self.results = results
        self.best_model = best_model
        self.best_model_name = best_model_name
        
        return results, best_model, best_model_name
    
    def create_visualizations(self, X_test, y_test):
        """Create evaluation visualizations"""
        if not self.results or not self.best_model_name:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f'Video-Based Anxiety Prediction: {self.best_model_name}', fontsize=14, fontweight='bold')
        
        best_results = self.results[self.best_model_name]
        y_pred = best_results['y_test_pred']
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title('Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Model Comparison
        if len(self.results) > 1:
            names = list(self.results.keys())
            f1_scores = [self.results[name]['test_f1'] for name in names]
            accuracies = [self.results[name]['test_accuracy'] for name in names]
            
            x = np.arange(len(names))
            width = 0.35
            axes[1].bar(x - width/2, f1_scores, width, label='F1 Score', alpha=0.8)
            axes[1].bar(x + width/2, accuracies, width, label='Accuracy', alpha=0.8)
            axes[1].set_xlabel('Models')
            axes[1].set_ylabel('Score')
            axes[1].set_title('Model Comparison')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(names, rotation=45)
            axes[1].legend()
        
        # Feature Importance (if available)
        try:
            if hasattr(self.best_model, 'feature_importances_'):
                importances = self.best_model.feature_importances_
                indices = np.argsort(importances)[-10:]  # Top 10
                axes[2].barh(range(len(indices)), importances[indices])
                axes[2].set_yticks(range(len(indices)))
                axes[2].set_yticklabels([self.feature_names[i] for i in indices])
                axes[2].set_title('Top 10 Feature Importances')
            else:
                axes[2].text(0.5, 0.5, 'Feature Importance\nNot Available', ha='center', va='center')
                axes[2].set_title('Feature Importance')
        except:
            axes[2].text(0.5, 0.5, 'Feature Importance\nError', ha='center', va='center')
        
        plt.tight_layout()
        plt.show()
    
    def fit(self, dataset_folder_path, use_feature_selection=True):
        """Complete training pipeline for video data"""
        logger.info("=== Starting Video-Based Anxiety Prediction Training ===")
        
        try:
            # Load video dataset
            df = self.load_video_dataset(dataset_folder_path)
            
            # Get file splits
            train_files, validate_files, test_files = self.load_file_lists(dataset_folder_path)
            
            # Feature engineering
            df, feature_names = self.enhanced_feature_engineering(df)
            self.feature_names = feature_names
            
            # Split data
            train_df, validate_df, test_df = self.train_validate_test_split(df, train_files, validate_files, test_files)
            
            if len(train_df) == 0 or len(test_df) == 0:
                raise ValueError("Training or test set is empty!")
            
            # Prepare features
            X_train = train_df[feature_names].values
            y_train = train_df['Anxiety'].values
            X_val = validate_df[feature_names].values if len(validate_df) > 0 else X_train
            y_val = validate_df['Anxiety'].values if len(validate_df) > 0 else y_train
            X_test = test_df[feature_names].values
            y_test = test_df['Anxiety'].values
            
            # Scaling
            self.scaler = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            X_test_scaled = self.scaler.transform(X_test)
            
            logger.info(f"Final shapes: Train {X_train_scaled.shape}, Test {X_test_scaled.shape}")
            
            # Train models
            self.train_models(X_train_scaled, y_train, X_val_scaled, y_val)
            
            # Evaluate
            self.evaluate_models(X_val_scaled, y_val, X_test_scaled, y_test)
            
            # Visualizations
            self.create_visualizations(X_test_scaled, y_test)
            
            self.is_trained = True
            logger.info("=== Training Complete ===")
            
            if self.best_model_name:
                best_results = self.results[self.best_model_name]
                logger.info(f"Best Model: {self.best_model_name}")
                logger.info(f"Test F1: {best_results['test_f1']:.4f}")
                logger.info(f"Test Accuracy: {best_results['test_accuracy']:.4f}")
            
            return self
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def predict_video(self, video_path):
        """Predict anxiety for a single video"""
        if not self.is_trained:
            raise ValueError("Model not trained yet!")
        
        # Extract features
        features = self.extract_video_features(video_path)
        if not features:
            return {'error': 'Could not extract features from video'}
        
        try:
            # Create DataFrame and engineer features (simplified version)
            df = pd.DataFrame([features])
            
            # Add basic synthetic emotion scores for prediction
            # In practice, you'd have a separate emotion recognition model
            activity_level = features.get('activity_level', 0)
            motion_consistency = features.get('motion_consistency', 1)
            brightness_stability = features.get('brightness_stability', 1)
            face_area_ratio = features.get('face_area_ratio', 0)
            
            # Synthetic emotion estimation
            df['Boredom'] = max(0, min(3, int(3 * (1 - activity_level))))
            df['Engagement'] = max(0, min(3, int(3 * activity_level * (face_area_ratio > 0))))
            df['Confusion'] = max(0, min(3, int(3 * (1 - brightness_stability))))
            df['Frustration'] = max(0, min(3, int(3 * activity_level * (1 - motion_consistency))))
            
            # Apply same feature engineering as training
            df['Confusion_Frustration_Sum'] = df['Confusion'] + df['Frustration']
            df['Total_Negative_Emotion'] = df['Boredom'] + df['Confusion'] + df['Frustration']
            df['Engagement_vs_Negative_Ratio'] = df['Engagement'] / (df['Total_Negative_Emotion'] + 1)
            df['Emotional_Balance'] = df['Engagement'] - df['Total_Negative_Emotion']
            
            # Video-specific features
            if 'motion_consistency' in features and 'activity_level' in features:
                df['Motion_Activity_Ratio'] = motion_consistency / (activity_level + 1e-6)
                df['Visual_Stability'] = brightness_stability * motion_consistency
                df['Face_Engagement_Score'] = face_area_ratio * df['Engagement'].iloc[0]
            
            # Fill missing features with defaults
            for feature_name in self.feature_names:
                if feature_name not in df.columns:
                    df[feature_name] = 0
            
            # Select and scale features
            X_new = df[self.feature_names].values
            X_new_scaled = self.scaler.transform(X_new)
            
            # Predict
            prediction = self.best_model.predict(X_new_scaled)[0]
            
            try:
                proba = self.best_model.predict_proba(X_new_scaled)[0]
                confidence = max(proba)
            except:
                proba = None
                confidence = None
            
            return {
                'prediction': int(prediction),
                'prediction_label': 'Anxiety Detected' if prediction == 1 else 'No Anxiety',
                'confidence': confidence,
                'video_features': {
                    'duration': features.get('duration', 0),
                    'activity_level': activity_level,
                    'motion_consistency': motion_consistency,
                    'face_detected': face_area_ratio > 0
                },
                'estimated_emotions': {
                    'boredom': int(df['Boredom'].iloc[0]),
                    'engagement': int(df['Engagement'].iloc[0]),
                    'confusion': int(df['Confusion'].iloc[0]),
                    'frustration': int(df['Frustration'].iloc[0])
                }
            }
            
        except Exception as e:
            return {'error': f'Prediction failed: {str(e)}'}
    
    def save_model(self, save_path='video_anxiety_model.joblib'):
        """Save the trained model"""
        if not self.is_trained:
            logger.error("Model not trained yet!")
            return
        
        model_data = {
            'best_model': self.best_model,
            'best_model_name': self.best_model_name,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'results': self.results
        }
        
        joblib.dump(model_data, save_path)
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, model_path):
        """Load a saved model"""
        try:
            model_data = joblib.load(model_path)
            self.best_model = model_data['best_model']
            self.best_model_name = model_data['best_model_name']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.results = model_data.get('results', {})
            self.is_trained = True
            logger.info(f"Model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")


def main():
    """Main execution function"""
    
    # Create predictor
    predictor = VideoAnxietyPredictor(random_state=42)
    
    # UPDATE THIS PATH to match your video dataset folder
    dataset_folder = "./dataset"  # Change this to your actual path
    
    try:
        # Train the model
        logger.info("Starting training with video dataset...")
        predictor.fit(dataset_folder_path=dataset_folder)
        
        # Save the trained model
        predictor.save_model('video_anxiety_model.joblib')
        
        # Test prediction on a sample video
        dataset_path = Path(dataset_folder)
        video_files = list(dataset_path.rglob('*.avi'))
        
        if video_files:
            test_video = video_files[0]  # Use first video for testing
            logger.info(f"\nTesting prediction on: {test_video}")
            result = predictor.predict_video(str(test_video))
            logger.info(f"Prediction result: {result}")
        
        logger.info("\n=== Training and Testing Complete ===")
        
    except Exception as e:
        logger.error(f"Main execution failed: {e}")
        
        # Provide helpful guidance
        logger.info("\nTroubleshooting tips:")
        logger.info("1. Ensure OpenCV is installed: pip install opencv-python")
        logger.info("2. Check that video files are accessible and not corrupted")
        logger.info("3. Verify the dataset folder path is correct")
        logger.info("4. Make sure you have sufficient disk space and memory")


if __name__ == "__main__":
    main()