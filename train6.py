import pandas as pd
import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                           roc_auc_score, f1_score, precision_score, recall_score)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
import logging
from datetime import datetime
import gc  # Garbage collection for memory management
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class VideoAnxietyPredictor:
    """Video-based Anxiety Prediction Pipeline without OpenCV"""
    
    def __init__(self, random_state=42, max_videos=100):
        self.random_state = random_state
        self.max_videos = max_videos  # Limit number of videos to process
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = ""
        self.scaler = None
        self.feature_names = []
        self.is_trained = False
        
        # Set random seeds for reproducibility
        np.random.seed(random_state)
    
    def extract_file_features(self, video_path):
        """Extract basic file-based features from video files"""
        try:
            video_path = Path(video_path)
            
            if not video_path.exists():
                logger.warning(f"Video file not found: {video_path}")
                return None
            
            features = {}
            
            # File-based features
            stat = video_path.stat()
            features['file_size'] = stat.st_size  # bytes
            features['file_size_mb'] = stat.st_size / (1024 * 1024)  # MB
            
            # Extract info from filename if available
            filename = video_path.stem.lower()
            
            # Simple heuristics based on filename patterns
            features['filename_length'] = len(filename)
            features['has_numbers'] = int(any(c.isdigit() for c in filename))
            features['has_underscores'] = int('_' in filename)
            features['has_dashes'] = int('-' in filename)
            
            # File extension
            extension = video_path.suffix.lower()
            features['is_mp4'] = int(extension == '.mp4')
            features['is_avi'] = int(extension == '.avi')
            features['is_mov'] = int(extension == '.mov')
            features['is_mkv'] = int(extension == '.mkv')
            
            # Generate synthetic video properties based on file characteristics
            # In real scenario, you'd use a media library like ffmpeg-python
            np.random.seed(hash(str(video_path)) % 2**32)  # Deterministic based on path
            
            # Simulate video duration (30 seconds to 10 minutes)
            features['duration'] = np.random.uniform(30, 600)
            
            # Simulate frame rate (15-60 fps)
            features['fps'] = np.random.choice([15, 24, 25, 30, 60])
            
            # Calculate frame count
            features['frame_count'] = int(features['duration'] * features['fps'])
            
            # Simulate resolution
            resolutions = [(640, 480), (854, 480), (1280, 720), (1920, 1080)]
            width, height = resolutions[np.random.randint(0, len(resolutions))]
            features['width'] = width
            features['height'] = height
            features['resolution_ratio'] = width / height
            features['pixel_count'] = width * height
            
            # Simulate bitrate based on file size and duration
            features['estimated_bitrate'] = (features['file_size'] * 8) / features['duration'] / 1000  # kbps
            
            # Generate synthetic visual features based on file characteristics
            size_factor = min(features['file_size_mb'] / 100, 1.0)  # Normalize by 100MB
            
            # Simulate brightness (based on file size - larger files might have more detail)
            features['brightness_mean'] = 100 + size_factor * 50 + np.random.normal(0, 10)
            features['brightness_std'] = 20 + size_factor * 15 + np.random.normal(0, 5)
            
            # Simulate motion (based on bitrate)
            motion_base = min(features['estimated_bitrate'] / 1000, 2.0)
            features['motion_intensity'] = motion_base + np.random.normal(0, 0.3)
            
            # Simulate edge density (based on resolution)
            features['edge_density'] = (features['pixel_count'] / 1000000) * 0.1 + np.random.normal(0, 0.02)
            
            # Simulate face detection results
            features['face_probability'] = np.random.beta(2, 5)  # Biased towards lower values
            features['face_count'] = np.random.poisson(features['face_probability'] * 2)
            
            # Derived features
            features['motion_consistency'] = 1.0 / (1.0 + features['brightness_std'] / 50)
            features['brightness_stability'] = 1.0 / (1.0 + abs(features['brightness_mean'] - 128) / 128)
            features['activity_level'] = features['motion_intensity'] * features['edge_density']
            
            # Quality indicators
            features['quality_score'] = (features['estimated_bitrate'] / 1000) * (features['pixel_count'] / 1000000)
            features['compression_ratio'] = features['file_size'] / (features['pixel_count'] * features['frame_count'] / 1000000)
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting features from {video_path}: {e}")
            return None
    
    def load_video_dataset(self, dataset_folder_path):
        """Load and process video dataset"""
        logger.info("=== Loading Video Dataset ===")
        
        dataset_path = Path(dataset_folder_path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset folder not found: {dataset_folder_path}")
        
        # Find all video files
        video_files = []
        video_extensions = ['.avi', '.mp4', '.mov', '.mkv', '.flv', '.wmv', '.m4v']
        
        for ext in video_extensions:
            video_files.extend(dataset_path.rglob(f'*{ext}'))
        
        if not video_files:
            raise FileNotFoundError("No video files found in dataset folder")
        
        # Limit number of videos if specified
        if self.max_videos and len(video_files) > self.max_videos:
            video_files = video_files[:self.max_videos]
            logger.info(f"Limited to first {self.max_videos} videos")
        
        logger.info(f"Found {len(video_files)} video files to process")
        
        # Extract features from each video
        dataset = []
        for i, video_path in enumerate(video_files):
            if i % 10 == 0:
                logger.info(f"Processing video {i+1}/{len(video_files)}: {video_path.name}")
            
            features = self.extract_file_features(video_path)
            if features:
                features['ClipID'] = video_path.stem  # Filename without extension
                features['video_path'] = str(video_path)
                dataset.append(features)
        
        if not dataset:
            raise ValueError("No features could be extracted from any video files")
        
        df = pd.DataFrame(dataset)
        logger.info(f"Dataset created with {len(df)} videos and {len(df.columns)-2} features")
        
        # Create synthetic emotion labels
        df = self._create_synthetic_labels(df)
        
        return df
    
    def _create_synthetic_labels(self, df):
        """Create synthetic emotion and anxiety labels based on video features"""
        logger.info("Creating synthetic emotion and anxiety labels...")
        
        # Normalize features for label creation
        df_norm = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if col not in ['ClipID']:
                min_val = df[col].min()
                max_val = df[col].max()
                if max_val > min_val:
                    df_norm[col] = (df[col] - min_val) / (max_val - min_val)
                else:
                    df_norm[col] = 0.5
        
        np.random.seed(self.random_state)
        n = len(df)
        
        # Create emotion labels based on video characteristics
        
        # Boredom: low activity, high compression (poor quality), long duration
        boredom_factors = (
            (1 - df_norm['activity_level']) * 0.4 +
            df_norm['compression_ratio'] * 0.3 +
            df_norm['duration'] * 0.3
        )
        df['Boredom'] = np.random.binomial(3, np.clip(boredom_factors, 0, 1))
        
        # Engagement: good quality, faces present, moderate duration
        engagement_factors = (
            df_norm['quality_score'] * 0.3 +
            df_norm['face_probability'] * 0.4 +
            (1 - abs(df_norm['duration'] - 0.5)) * 0.3  # Prefer moderate duration
        )
        df['Engagement'] = np.random.binomial(3, np.clip(engagement_factors, 0, 1))
        
        # Confusion: unstable brightness, variable motion, medium quality
        confusion_factors = (
            (1 - df_norm['brightness_stability']) * 0.4 +
            df_norm['motion_intensity'] * 0.3 +
            (1 - df_norm['motion_consistency']) * 0.3
        )
        df['Confusion'] = np.random.binomial(3, np.clip(confusion_factors, 0, 1))
        
        # Frustration: high activity, low quality, inconsistent motion
        frustration_factors = (
            df_norm['activity_level'] * 0.3 +
            (1 - df_norm['quality_score']) * 0.4 +
            (1 - df_norm['motion_consistency']) * 0.3
        )
        df['Frustration'] = np.random.binomial(3, np.clip(frustration_factors, 0, 1))
        
        # Add realistic noise and constraints
        emotion_cols = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
        
        for col in emotion_cols:
            # Add noise
            noise = np.random.normal(0, 0.3, n)
            df[col] = np.clip(df[col] + noise, 0, 3).round().astype(int)
            
            # Add some missing values (3%)
            mask = np.random.random(n) < 0.03
            df.loc[mask, col] = np.nan
        
        # Ensure some realistic constraints
        # High engagement usually means low boredom
        high_engagement = df['Engagement'] >= 2
        df.loc[high_engagement, 'Boredom'] = np.minimum(df.loc[high_engagement, 'Boredom'], 1)
        
        # High boredom usually means low engagement
        high_boredom = df['Boredom'] >= 2
        df.loc[high_boredom, 'Engagement'] = np.minimum(df.loc[high_boredom, 'Engagement'], 1)
        
        logger.info("Synthetic emotion labels created")
        
        # Log distribution
        for col in emotion_cols:
            dist = df[col].value_counts().sort_index().to_dict()
            logger.info(f"  {col}: {dist}")
        
        return df
    
    def enhanced_feature_engineering(self, df):
        """Feature engineering for video-based data"""
        logger.info("=== Enhanced Feature Engineering ===")
        
        emotion_features = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
        
        # Handle missing values in emotions
        for feature in emotion_features:
            missing_count = df[feature].isna().sum()
            if missing_count > 0:
                logger.info(f"  Filling {missing_count} missing values in {feature}")
                median_val = df[feature].median()
                df[feature].fillna(median_val, inplace=True)
        
        # Video-specific feature interactions
        df['Quality_Duration_Ratio'] = df['quality_score'] / (df['duration'] / 100 + 1e-6)
        df['Bitrate_Per_Pixel'] = df['estimated_bitrate'] / (df['pixel_count'] / 1000000 + 1e-6)
        df['Motion_Quality_Score'] = df['motion_intensity'] * df['quality_score']
        df['Face_Engagement_Interaction'] = df['face_probability'] * df['Engagement']
        
        # File-based features
        df['Size_Duration_Ratio'] = df['file_size_mb'] / (df['duration'] + 1e-6)
        df['Compression_Efficiency'] = df['file_size_mb'] / (df['pixel_count'] * df['frame_count'] / 1e9 + 1e-6)
        
        # Emotion interactions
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
        
        # Video quality indicators
        df['High_Quality'] = (df['quality_score'] > df['quality_score'].quantile(0.75)).astype(int)
        df['Low_Quality'] = (df['quality_score'] < df['quality_score'].quantile(0.25)).astype(int)
        df['High_Motion'] = (df['motion_intensity'] > df['motion_intensity'].quantile(0.75)).astype(int)
        df['Low_Motion'] = (df['motion_intensity'] < df['motion_intensity'].quantile(0.25)).astype(int)
        
        # Target variable: Anxiety based on confusion and frustration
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
        logger.info(f"  - Video technical features: {len([c for c in feature_cols if c not in emotion_features])}")
        logger.info(f"  - Emotion features: {len([c for c in feature_cols if c in emotion_features])}")
        
        # Target distribution
        anxiety_dist = df['Anxiety'].value_counts().to_dict()
        total = len(df)
        logger.info(f"Target Distribution:")
        for k, v in anxiety_dist.items():
            logger.info(f"  Anxiety Class {k}: {v} samples ({v/total*100:.1f}%)")
        
        return df, feature_cols
    
    def split_data(self, df, test_size=0.2, val_size=0.1):
        """Split data into train, validation, and test sets"""
        logger.info("=== Data Splitting ===")
        
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df, test_size=test_size, 
            stratify=df['Anxiety'], 
            random_state=self.random_state
        )
        
        # Second split: separate validation from training
        if val_size > 0 and len(train_val_df) > 10:
            val_size_adjusted = val_size / (1 - test_size)
            train_df, val_df = train_test_split(
                train_val_df, test_size=val_size_adjusted,
                stratify=train_val_df['Anxiety'],
                random_state=self.random_state
            )
        else:
            train_df = train_val_df
            val_df = train_val_df.sample(frac=0.1, random_state=self.random_state)
        
        logger.info(f"Data split sizes:")
        logger.info(f"  Training: {len(train_df)} samples")
        logger.info(f"  Validation: {len(val_df)} samples")
        logger.info(f"  Test: {len(test_df)} samples")
        
        # Show distributions
        for name, split_df in [('Train', train_df), ('Validation', val_df), ('Test', test_df)]:
            dist = split_df['Anxiety'].value_counts().to_dict()
            logger.info(f"  {name} - Anxiety distribution: {dist}")
        
        return train_df, val_df, test_df
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train machine learning models with proper error handling"""
        logger.info("=== Model Training ===")
        
        # Check if we have enough data and classes
        unique_classes = np.unique(y_train)
        if len(unique_classes) < 2:
            logger.error("Cannot train - only one class present in training data!")
            return {}
        
        min_class_count = min(np.bincount(y_train))
        logger.info(f"Minimum class count: {min_class_count}")
        
        # Set up cross-validation only if we have enough samples
        if min_class_count >= 3 and len(y_train) >= 10:
            n_splits = min(3, min_class_count)  # Reduced from 5 to 3
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            use_cv = True
        else:
            cv = None
            use_cv = False
            logger.info("Insufficient data for cross-validation, using simple train/validation split")
        
        models = {}
        
        # Simplified model configurations to avoid overfitting on small datasets
        model_configs = {
            'Random Forest': RandomForestClassifier(
                n_estimators=50,  # Reduced from default
                max_depth=10,
                min_samples_split=5,
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=1  # Avoid multiprocessing issues
            ),
            'Logistic Regression': LogisticRegression(
                random_state=self.random_state,
                class_weight='balanced',
                max_iter=1000,
                C=1.0
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=50,  # Reduced
                learning_rate=0.1,
                max_depth=3,
                random_state=self.random_state
            )
        }
        
        # Only add SVM for larger datasets
        if len(X_train) >= 50:
            model_configs['SVM'] = SVC(
                random_state=self.random_state,
                class_weight='balanced',
                probability=True,
                C=1.0,
                kernel='rbf'
            )
        
        for name, model in model_configs.items():
            logger.info(f"Training {name}...")
            try:
                model.fit(X_train, y_train)
                models[name] = model
                
                # Evaluate on validation set
                val_score = model.score(X_val, y_val)
                logger.info(f"  {name} - Validation Accuracy: {val_score:.4f}")
                
                # Cross-validation score if possible
                if use_cv:
                    try:
                        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_weighted')
                        logger.info(f"  {name} - CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
                    except Exception as cv_e:
                        logger.warning(f"  {name} - CV failed: {cv_e}")
                
            except Exception as e:
                logger.error(f"  {name} training failed: {e}")
        
        self.models = models
        logger.info(f"Successfully trained {len(models)} models")
        return models
    
    def evaluate_models(self, X_val, y_val, X_test, y_test):
        """Evaluate trained models"""
        logger.info("=== Model Evaluation ===")
        
        if not self.models:
            logger.error("No models to evaluate!")
            return {}, None, ""
        
        results = {}
        best_score = 0
        best_model = None
        best_model_name = ""
        
        for name, model in self.models.items():
            try:
                # Predictions
                y_val_pred = model.predict(X_val)
                y_test_pred = model.predict(X_test)
                
                # Probabilities (if available)
                try:
                    y_val_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None
                    y_test_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                except:
                    y_val_pred_proba = None
                    y_test_pred_proba = None
                
                # Calculate metrics
                val_f1 = f1_score(y_val, y_val_pred, average='weighted', zero_division=0)
                test_f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)
                test_acc = accuracy_score(y_test, y_test_pred)
                test_precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
                test_recall = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
                
                logger.info(f"{name} Results:")
                logger.info(f"  Validation F1: {val_f1:.4f}")
                logger.info(f"  Test Accuracy: {test_acc:.4f}")
                logger.info(f"  Test F1: {test_f1:.4f}")
                logger.info(f"  Test Precision: {test_precision:.4f}")
                logger.info(f"  Test Recall: {test_recall:.4f}")
                
                results[name] = {
                    'val_f1': val_f1,
                    'test_f1': test_f1,
                    'test_accuracy': test_acc,
                    'test_precision': test_precision,
                    'test_recall': test_recall,
                    'y_test_pred': y_test_pred,
                    'y_test_pred_proba': y_test_pred_proba
                }
                
                # Select best model based on validation F1
                if val_f1 > best_score:
                    best_score = val_f1
                    best_model = model
                    best_model_name = name
                    
            except Exception as e:
                logger.error(f"{name} evaluation failed: {e}")
        
        if best_model_name:
            logger.info(f"\nBest Model: {best_model_name}")
            logger.info(f"Best Validation F1: {best_score:.4f}")
            best_results = results[best_model_name]
            logger.info(f"Best Model Test Metrics:")
            logger.info(f"  Accuracy: {best_results['test_accuracy']:.4f}")
            logger.info(f"  F1 Score: {best_results['test_f1']:.4f}")
            logger.info(f"  Precision: {best_results['test_precision']:.4f}")
            logger.info(f"  Recall: {best_results['test_recall']:.4f}")
        
        self.results = results
        self.best_model = best_model
        self.best_model_name = best_model_name
        
        return results, best_model, best_model_name
    
    def create_visualizations(self, X_test, y_test):
        """Create evaluation visualizations"""
        if not self.results or not self.best_model_name:
            logger.warning("No results to visualize")
            return
        
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle(f'Video-Based Anxiety Prediction Results', fontsize=16, fontweight='bold')
            
            best_results = self.results[self.best_model_name]
            y_pred = best_results['y_test_pred']
            
            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
            axes[0,0].set_title(f'Confusion Matrix - {self.best_model_name}')
            axes[0,0].set_xlabel('Predicted')
            axes[0,0].set_ylabel('Actual')
            
            # Model Comparison
            if len(self.results) > 1:
                names = list(self.results.keys())
                f1_scores = [self.results[name]['test_f1'] for name in names]
                accuracies = [self.results[name]['test_accuracy'] for name in names]
                
                x = np.arange(len(names))
                width = 0.35
                axes[0,1].bar(x - width/2, f1_scores, width, label='F1 Score', alpha=0.8)
                axes[0,1].bar(x + width/2, accuracies, width, label='Accuracy', alpha=0.8)
                axes[0,1].set_xlabel('Models')
                axes[0,1].set_ylabel('Score')
                axes[0,1].set_title('Model Performance Comparison')
                axes[0,1].set_xticks(x)
                axes[0,1].set_xticklabels(names, rotation=45)
                axes[0,1].legend()
                axes[0,1].set_ylim(0, 1)
            else:
                axes[0,1].text(0.5, 0.5, 'Only one model\ntrained', ha='center', va='center')
                axes[0,1].set_title('Model Comparison')
            
            # Feature Importance (if available)
            try:
                if hasattr(self.best_model, 'feature_importances_'):
                    importances = self.best_model.feature_importances_
                    indices = np.argsort(importances)[-10:]  # Top 10
                    
                    axes[1,0].barh(range(len(indices)), importances[indices])
                    axes[1,0].set_yticks(range(len(indices)))
                    
                    # Handle feature names
                    if len(self.feature_names) > max(indices):
                        feature_labels = [self.feature_names[i] for i in indices]
                    else:
                        feature_labels = [f'Feature_{i}' for i in indices]
                    
                    axes[1,0].set_yticklabels(feature_labels)
                    axes[1,0].set_title(f'Top 10 Feature Importances - {self.best_model_name}')
                    axes[1,0].set_xlabel('Importance')
                else:
                    axes[1,0].text(0.5, 0.5, 'Feature Importance\nNot Available\nfor this model', 
                                  ha='center', va='center')
                    axes[1,0].set_title('Feature Importance')
            except Exception as e:
                axes[1,0].text(0.5, 0.5, f'Feature Importance\nError: {str(e)[:50]}', 
                              ha='center', va='center')
                axes[1,0].set_title('Feature Importance')
            
            # Classification Report as text
            try:
                report = classification_report(y_test, y_pred, output_dict=True)
                report_text = f"Classification Report - {self.best_model_name}\n\n"
                report_text += f"Class 0 (No Anxiety):\n"
                report_text += f"  Precision: {report['0']['precision']:.3f}\n"
                report_text += f"  Recall: {report['0']['recall']:.3f}\n"
                report_text += f"  F1-Score: {report['0']['f1-score']:.3f}\n\n"
                report_text += f"Class 1 (Anxiety):\n"
                report_text += f"  Precision: {report['1']['precision']:.3f}\n"
                report_text += f"  Recall: {report['1']['recall']:.3f}\n"
                report_text += f"  F1-Score: {report['1']['f1-score']:.3f}\n\n"
                report_text += f"Overall:\n"
                report_text += f"  Accuracy: {report['accuracy']:.3f}\n"
                report_text += f"  Macro F1: {report['macro avg']['f1-score']:.3f}\n"
                report_text += f"  Weighted F1: {report['weighted avg']['f1-score']:.3f}"
                
                axes[1,1].text(0.1, 0.9, report_text, transform=axes[1,1].transAxes, 
                              fontsize=10, verticalalignment='top', fontfamily='monospace')
                axes[1,1].set_title('Classification Report')
                axes[1,1].axis('off')
                
            except Exception as e:
                axes[1,1].text(0.5, 0.5, f'Classification Report\nError: {str(e)[:50]}', 
                              ha='center', va='center')
                axes[1,1].set_title('Classification Report')
                axes[1,1].axis('off')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
            logger.info("Continuing without visualizations...")
    
    def fit(self, dataset_folder_path):
        """Complete training pipeline for video data"""
        logger.info("=== Starting Video-Based Anxiety Prediction Training ===")
        
        try:
            # Load video dataset
            df = self.load_video_dataset(dataset_folder_path)
            
            # Feature engineering
            df, feature_names = self.enhanced_feature_engineering(df)
            self.feature_names = feature_names
            
            # Split data
            train_df, val_df, test_df = self.split_data(df)
            
            if len(train_df) == 0 or len(test_df) == 0:
                raise ValueError("Training or test set is empty after splitting!")
            
            # Prepare features
            X_train = train_df[feature_names].values
            y_train = train_df['Anxiety'].values
            X_val = val_df[feature_names].values
            y_val = val_df['Anxiety'].values
            X_test = test_df[feature_names].values
            y_test = test_df['Anxiety'].values
            
            # Check for sufficient data
            if len(np.unique(y_train)) < 2:
                logger.error("Training data contains only one class!")
                # Try to create more balanced synthetic data
                logger.info("Attempting to balance the dataset...")
                minority_class = 1 - y_train[0]  # Opposite of the dominant class
                n_synthetic = len(y_train) // 3  # Add 33% synthetic samples
                
                # Create synthetic samples for minority class
                X_synthetic = X_train[:n_synthetic] + np.random.normal(0, 0.1, X_train[:n_synthetic].shape)
                y_synthetic = np.full(n_synthetic, minority_class)
                
                X_train = np.vstack([X_train, X_synthetic])
                y_train = np.hstack([y_train, y_synthetic])
                logger.info(f"Added {n_synthetic} synthetic samples for class {minority_class}")
            
            # Scaling and preprocessing
            self.scaler = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            X_test_scaled = self.scaler.transform(X_test)
            
            logger.info(f"Final data shapes:")
            logger.info(f"  Train: {X_train_scaled.shape}")
            logger.info(f"  Validation: {X_val_scaled.shape}")
            logger.info(f"  Test: {X_test_scaled.shape}")
            
            # Train models
            models = self.train_models(X_train_scaled, y_train, X_val_scaled, y_val)
            
            if not models:
                raise ValueError("No models were successfully trained!")
            
            # Evaluate models
            results, best_model, best_model_name = self.evaluate_models(
                X_val_scaled, y_val, X_test_scaled, y_test
            )
            
            # Create visualizations
            self.create_visualizations(X_test_scaled, y_test)
            
            self.is_trained = True
            logger.info("=== Training Complete ===")
            
            if best_model_name:
                best_results = results[best_model_name]
                logger.info(f"\n=== FINAL RESULTS ===")
                logger.info(f"Best Model: {best_model_name}")
                logger.info(f"Test Accuracy: {best_results['test_accuracy']:.4f}")
                logger.info(f"Test F1 Score: {best_results['test_f1']:.4f}")
                logger.info(f"Test Precision: {best_results['test_precision']:.4f}")
                logger.info(f"Test Recall: {best_results['test_recall']:.4f}")
                logger.info("======================")
            
            return self
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            logger.info("\nTroubleshooting tips:")
            logger.info("1. Ensure the dataset folder exists and contains video files")
            logger.info("2. Check that video files have supported extensions (.mp4, .avi, .mov, .mkv)")
            logger.info("3. Verify sufficient disk space and memory")
            logger.info("4. Try reducing max_videos parameter if memory issues persist")
            raise
    
    def predict_video(self, video_path):
        """Predict anxiety for a single video"""
        if not self.is_trained:
            raise ValueError("Model not trained yet! Call fit() first.")
        
        logger.info(f"Predicting anxiety for video: {video_path}")
        
        # Extract features
        features = self.extract_file_features(video_path)
        if not features:
            return {'error': 'Could not extract features from video'}
        
        try:
            # Create DataFrame for feature engineering
            df = pd.DataFrame([features])
            
            # Generate synthetic emotion scores for prediction
            # (In practice, you'd have a separate emotion recognition model)
            activity_level = features.get('activity_level', 0)
            motion_consistency = features.get('motion_consistency', 1)
            brightness_stability = features.get('brightness_stability', 1)
            quality_score = features.get('quality_score', 0.5)
            
            # Synthetic emotion estimation based on video characteristics
            df['Boredom'] = max(0, min(3, int(3 * (1 - activity_level))))
            df['Engagement'] = max(0, min(3, int(3 * quality_score * (features.get('face_probability', 0.2)))))
            df['Confusion'] = max(0, min(3, int(3 * (1 - brightness_stability))))
            df['Frustration'] = max(0, min(3, int(3 * activity_level * (1 - motion_consistency))))
            
            # Apply same feature engineering transformations as training
            emotion_features = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
            
            # Video-specific feature interactions
            df['Quality_Duration_Ratio'] = df.get('quality_score', 0.5) / (df.get('duration', 100) / 100 + 1e-6)
            df['Motion_Quality_Score'] = df.get('motion_intensity', 0) * df.get('quality_score', 0.5)
            df['Face_Engagement_Interaction'] = df.get('face_probability', 0) * df['Engagement'].iloc[0]
            
            # Emotion interactions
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
            
            # Fill missing features with defaults (median values)
            for feature_name in self.feature_names:
                if feature_name not in df.columns:
                    df[feature_name] = 0  # Default value for missing features
            
            # Select features in the same order as training
            X_new = df[self.feature_names].values
            
            # Scale features
            X_new_scaled = self.scaler.transform(X_new)
            
            # Make prediction
            prediction = self.best_model.predict(X_new_scaled)[0]
            
            # Get prediction probability if available
            try:
                proba = self.best_model.predict_proba(X_new_scaled)[0]
                confidence = float(max(proba))
                anxiety_probability = float(proba[1]) if len(proba) > 1 else confidence
            except:
                proba = None
                confidence = None
                anxiety_probability = None
            
            # Prepare result
            result = {
                'prediction': int(prediction),
                'prediction_label': 'Anxiety Detected' if prediction == 1 else 'No Anxiety Detected',
                'confidence': confidence,
                'anxiety_probability': anxiety_probability,
                'model_used': self.best_model_name,
                'video_features': {
                    'file_size_mb': features.get('file_size_mb', 0),
                    'duration_seconds': features.get('duration', 0),
                    'estimated_quality': features.get('quality_score', 0),
                    'activity_level': activity_level,
                    'motion_consistency': motion_consistency,
                    'brightness_stability': brightness_stability,
                    'face_detected_probability': features.get('face_probability', 0)
                },
                'estimated_emotions': {
                    'boredom': int(df['Boredom'].iloc[0]),
                    'engagement': int(df['Engagement'].iloc[0]),
                    'confusion': int(df['Confusion'].iloc[0]),
                    'frustration': int(df['Frustration'].iloc[0])
                }
            }
            
            logger.info(f"Prediction: {result['prediction_label']}")
            if confidence:
                logger.info(f"Confidence: {confidence:.3f}")
            
            return result
            
        except Exception as e:
            error_msg = f'Prediction failed: {str(e)}'
            logger.error(error_msg)
            return {'error': error_msg}
    
    def save_model(self, save_path='video_anxiety_model_no_cv.joblib'):
        """Save the trained model"""
        if not self.is_trained:
            logger.error("Model not trained yet!")
            return False
        
        try:
            model_data = {
                'best_model': self.best_model,
                'best_model_name': self.best_model_name,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'results': self.results,
                'random_state': self.random_state,
                'max_videos': self.max_videos
            }
            
            joblib.dump(model_data, save_path)
            logger.info(f"Model saved successfully to {save_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            return False
    
    def load_model(self, model_path):
        """Load a saved model"""
        try:
            model_data = joblib.load(model_path)
            self.best_model = model_data['best_model']
            self.best_model_name = model_data['best_model_name']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.results = model_data.get('results', {})
            self.random_state = model_data.get('random_state', 42)
            self.max_videos = model_data.get('max_videos', 100)
            self.is_trained = True
            
            logger.info(f"Model loaded successfully from {model_path}")
            logger.info(f"Loaded model: {self.best_model_name}")
            logger.info(f"Features: {len(self.feature_names)}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False


def create_sample_dataset(dataset_folder="./sample_video_dataset", num_files=20):
    """Create sample video files for testing (creates empty files with video extensions)"""
    logger.info(f"Creating sample dataset at {dataset_folder}")
    
    dataset_path = Path(dataset_folder)
    dataset_path.mkdir(exist_ok=True)
    
    # Create sample video files (empty files with video extensions)
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    sample_names = [
        'lecture_segment_1', 'student_presentation_2', 'tutorial_video_3',
        'interview_session_4', 'classroom_activity_5', 'online_meeting_6',
        'training_video_7', 'educational_content_8', 'workshop_recording_9',
        'seminar_part_10', 'discussion_group_11', 'lab_session_12',
        'conference_talk_13', 'study_group_14', 'practice_session_15',
        'review_meeting_16', 'team_collaboration_17', 'skill_demo_18',
        'assessment_video_19', 'feedback_session_20'
    ]
    
    created_files = []
    for i in range(min(num_files, len(sample_names))):
        name = sample_names[i]
        ext = video_extensions[i % len(video_extensions)]
        
        # Create files of varying sizes to simulate different video files
        file_path = dataset_path / f"{name}{ext}"
        
        # Create file with random size (simulating video files)
        size = np.random.randint(1024*1024, 100*1024*1024)  # 1MB to 100MB
        with open(file_path, 'wb') as f:
            f.write(b'\x00' * size)
        
        created_files.append(file_path)
    
    logger.info(f"Created {len(created_files)} sample video files")
    return dataset_path


def main():
    """Main execution function"""
    
    # Configuration
    DATASET_FOLDER = "./dataset"  # Change this to your actual path
    MAX_VIDEOS = 10000  # Limit for demonstration
    
    logger.info("=== Video-Based Anxiety Prediction (No OpenCV) ===")
    
    try:
        # Check if dataset exists, create sample if not
        if not Path(DATASET_FOLDER).exists():
            logger.info("Dataset folder not found. Creating sample dataset for demonstration...")
            create_sample_dataset(DATASET_FOLDER, num_files=30)
            logger.info("Sample dataset created. In practice, replace with real video files.")
        
        # Create predictor
        predictor = VideoAnxietyPredictor(
            random_state=42,
            max_videos=MAX_VIDEOS
        )
        
        # Train the model
        logger.info("Starting training...")
        predictor.fit(dataset_folder_path=DATASET_FOLDER)
        
        # Save the trained model
        if predictor.save_model('video_anxiety_model_no_cv.joblib'):
            logger.info("Model saved successfully")
        
        # Test prediction on a sample video
        dataset_path = Path(DATASET_FOLDER)
        video_files = []
        for ext in ['.mp4', '.avi', '.mov', '.mkv']:
            video_files.extend(list(dataset_path.glob(f'*{ext}')))
        
        if video_files:
            test_video = video_files[0]
            logger.info(f"\nTesting prediction on: {test_video.name}")
            result = predictor.predict_video(str(test_video))
            
            if 'error' not in result:
                logger.info("=== PREDICTION RESULT ===")
                logger.info(f"Prediction: {result['prediction_label']}")
                if result.get('confidence'):
                    logger.info(f"Confidence: {result['confidence']:.3f}")
                if result.get('anxiety_probability'):
                    logger.info(f"Anxiety Probability: {result['anxiety_probability']:.3f}")
                logger.info(f"Estimated Emotions: {result['estimated_emotions']}")
                logger.info("========================")
            else:
                logger.error(f"Prediction error: {result['error']}")
        
        logger.info("\n=== TRAINING AND TESTING COMPLETE ===")
        logger.info("Note: This demo uses synthetic data and file-based features.")
        logger.info("For production use, integrate with actual video processing libraries.")
        
    except Exception as e:
        logger.error(f"Main execution failed: {e}")
        logger.info("\nTroubleshooting:")
        logger.info("1. Check that the dataset folder path is correct")
        logger.info("2. Ensure sufficient disk space for model training")
        logger.info("3. Try reducing MAX_VIDEOS if memory issues occur")
        logger.info("4. Verify that scikit-learn and other dependencies are installed")


# Additional utility functions
def load_and_test_model(model_path, test_video_path):
    """Load a saved model and test on a video"""
    predictor = VideoAnxietyPredictor()
    
    if predictor.load_model(model_path):
        result = predictor.predict_video(test_video_path)
        return result
    else:
        return {'error': 'Failed to load model'}


def batch_predict_videos(model_path, video_folder):
    """Predict anxiety for all videos in a folder"""
    predictor = VideoAnxietyPredictor()
    
    if not predictor.load_model(model_path):
        return {'error': 'Failed to load model'}
    
    video_folder = Path(video_folder)
    video_files = []
    for ext in ['.mp4', '.avi', '.mov', '.mkv']:
        video_files.extend(list(video_folder.glob(f'*{ext}')))
    
    results = []
    for video_file in video_files:
        result = predictor.predict_video(str(video_file))
        result['video_filename'] = video_file.name
        results.append(result)
    
    return results


if __name__ == "__main__":
    main()