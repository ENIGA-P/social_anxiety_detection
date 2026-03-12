import numpy as np
import pandas as pd
import os
import logging
from datetime import datetime
import joblib
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, classification_report, 
                           confusion_matrix, roc_curve, precision_recall_curve)
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AnxietyPredictor:
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.scaler = None
        self.feature_names = None
        self.poly = None
        self.feature_selector = None
        self.is_trained = False
        
        # Set random seeds
        np.random.seed(random_state)
    
    def load_file_lists(self):
        """Load train, validate, and test file lists"""
        try:
            # Default file structure - modify based on your actual files
            train_files = ['train_data.csv']  # Add your training files
            validate_files = ['val_data.csv']  # Add your validation files  
            test_files = ['test_data.csv']  # Add your test files
            
            return train_files, validate_files, test_files
        except Exception as e:
            logger.warning(f"Could not load file lists: {e}")
            return [], [], []
    
    def load_data_from_files(self, dataset_folder_path, train_files, validate_files, test_files):
        """Load data from CSV files or folder"""
        try:
            # If dataset_folder_path is a single file
            if dataset_folder_path.endswith('.csv'):
                logger.info(f"Loading single CSV file: {dataset_folder_path}")
                df = pd.read_csv(dataset_folder_path)
                # Add a split column for train/val/test
                df['split'] = 'train'  # Default to train, you can modify this logic
                return df
            
            # If it's a folder path
            all_files = []
            splits = []
            
            for file_list, split_name in [(train_files, 'train'), 
                                        (validate_files, 'validate'), 
                                        (test_files, 'test')]:
                for filename in file_list:
                    filepath = os.path.join(dataset_folder_path, filename)
                    if os.path.exists(filepath):
                        df_temp = pd.read_csv(filepath)
                        df_temp['split'] = split_name
                        all_files.append(df_temp)
                    else:
                        logger.warning(f"File not found: {filepath}")
            
            if not all_files:
                # Try to load any CSV file in the folder
                csv_files = [f for f in os.listdir(dataset_folder_path) if f.endswith('.csv')]
                if csv_files:
                    logger.info(f"Loading first available CSV: {csv_files[0]}")
                    df = pd.read_csv(os.path.join(dataset_folder_path, csv_files[0]))
                    df['split'] = 'train'
                    return df
                else:
                    raise FileNotFoundError(f"No CSV files found in {dataset_folder_path}")
            
            df = pd.concat(all_files, ignore_index=True)
            logger.info(f"Loaded {len(df)} samples from {len(all_files)} files")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def enhanced_feature_engineering(self, df):
        """Create enhanced features from emotional states"""
        try:
            # Ensure required columns exist
            required_cols = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Handle missing target variable
            if 'Anxiety' not in df.columns:
                logger.warning("Target variable 'Anxiety' not found. Creating dummy target.")
                df['Anxiety'] = 0  # You'll need to replace this with actual labels
            
            logger.info("Creating enhanced features...")
            
            # Original features
            features_base = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
            
            # Basic interactions
            df['Confusion_Frustration_Sum'] = df['Confusion'] + df['Frustration']
            df['Confusion_Frustration_Product'] = df['Confusion'] * df['Frustration']
            df['Boredom_Confusion_Product'] = df['Boredom'] * df['Confusion']
            df['Low_Engagement_High_Confusion'] = ((df['Engagement'] <= 1) & (df['Confusion'] >= 2)).astype(int)
            df['High_Boredom_Low_Engagement'] = ((df['Boredom'] >= 2) & (df['Engagement'] <= 1)).astype(int)
            
            # Emotional features
            df['Total_Negative_Emotion'] = df['Boredom'] + df['Confusion'] + df['Frustration']
            df['Engagement_vs_Negative_Ratio'] = df['Engagement'] / (df['Total_Negative_Emotion'] + 1)
            df['Emotional_Balance'] = df['Engagement'] - df['Total_Negative_Emotion']
            df['Emotional_Volatility'] = df[features_base].std(axis=1)
            
            # Dominant emotion
            emotions_array = df[features_base].values
            df['Dominant_Emotion_Value'] = np.max(emotions_array, axis=1)
            df['Dominant_Emotion_Index'] = np.argmax(emotions_array, axis=1)
            df['Is_Engagement_Dominant'] = (df['Dominant_Emotion_Index'] == 1).astype(int)
            
            # Statistical features
            df['Emotion_Mean'] = df[features_base].mean(axis=1)
            df['Emotion_Variance'] = df[features_base].var(axis=1)
            df['Emotion_Range'] = df[features_base].max(axis=1) - df[features_base].min(axis=1)
            
            # Safe skewness and kurtosis calculation
            def safe_skew(x):
                try:
                    return stats.skew(x.dropna()) if len(x.dropna()) > 2 else 0
                except:
                    return 0
            
            def safe_kurtosis(x):
                try:
                    return stats.kurtosis(x.dropna()) if len(x.dropna()) > 2 else 0
                except:
                    return 0
            
            df['Emotion_Skewness'] = df[features_base].apply(safe_skew, axis=1)
            df['Emotion_Kurtosis'] = df[features_base].apply(safe_kurtosis, axis=1)
            
            # Polynomial features (degree 2)
            try:
                poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
                poly_features = poly.fit_transform(df[features_base])
                poly_feature_names = poly.get_feature_names_out(features_base)
                
                # Only add new polynomial features (not the original ones)
                for i, name in enumerate(poly_feature_names):
                    if name not in features_base:
                        df[f'poly_{name}'] = poly_features[:, i]
                
                self.poly = poly
            except Exception as e:
                logger.warning(f"Polynomial feature creation failed: {e}")
                self.poly = None
            
            # Threshold features
            df['High_Confusion'] = (df['Confusion'] >= 2).astype(int)
            df['High_Frustration'] = (df['Frustration'] >= 2).astype(int)
            df['Low_Engagement'] = (df['Engagement'] <= 1).astype(int)
            df['High_Boredom'] = (df['Boredom'] >= 2).astype(int)
            
            # Complex patterns
            df['Anxiety_Pattern_1'] = ((df['Confusion'] >= 1) & (df['Frustration'] >= 1)).astype(int)
            df['Anxiety_Pattern_2'] = ((df['Confusion'] >= 2) | (df['Frustration'] >= 2)).astype(int)
            df['Flow_State'] = ((df['Engagement'] >= 2) & (df['Confusion'] <= 1) & 
                               (df['Frustration'] <= 1) & (df['Boredom'] <= 1)).astype(int)
            
            # Get all feature names (exclude target and metadata)
            exclude_cols = ['Anxiety', 'split'] + [col for col in df.columns if col.startswith('Unnamed')]
            feature_names = [col for col in df.columns if col not in exclude_cols]
            
            # Handle infinite and NaN values
            for col in feature_names:
                df[col] = df[col].replace([np.inf, -np.inf], np.nan)
                df[col] = df[col].fillna(0)
            
            logger.info(f"Created {len(feature_names)} features")
            return df, feature_names
            
        except Exception as e:
            logger.error(f"Feature engineering failed: {e}")
            raise
    
    def train_validate_test_split(self, df, train_files, validate_files, test_files):
        """Split data based on the split column or create splits"""
        try:
            if 'split' in df.columns:
                train_df = df[df['split'] == 'train'].copy()
                validate_df = df[df['split'] == 'validate'].copy()
                test_df = df[df['split'] == 'test'].copy()
                
                # If validate or test is empty, create them from train
                if len(validate_df) == 0 or len(test_df) == 0:
                    train_temp, test_temp = train_test_split(
                        train_df, test_size=0.3, random_state=self.random_state, 
                        stratify=train_df['Anxiety'] if 'Anxiety' in train_df.columns else None
                    )
                    validate_temp, test_temp = train_test_split(
                        test_temp, test_size=0.5, random_state=self.random_state,
                        stratify=test_temp['Anxiety'] if 'Anxiety' in test_temp.columns else None
                    )
                    
                    if len(validate_df) == 0:
                        validate_df = validate_temp
                        train_df = train_temp
                    if len(test_df) == 0:
                        test_df = test_temp
                        
            else:
                # Create splits from scratch
                train_df, temp_df = train_test_split(
                    df, test_size=0.3, random_state=self.random_state,
                    stratify=df['Anxiety'] if 'Anxiety' in df.columns else None
                )
                validate_df, test_df = train_test_split(
                    temp_df, test_size=0.5, random_state=self.random_state,
                    stratify=temp_df['Anxiety'] if 'Anxiety' in temp_df.columns else None
                )
            
            logger.info(f"Data split - Train: {len(train_df)}, Validate: {len(validate_df)}, Test: {len(test_df)}")
            return train_df, validate_df, test_df
            
        except Exception as e:
            logger.error(f"Data splitting failed: {e}")
            raise
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train multiple models with hyperparameter tuning"""
        logger.info("=== Training Models ===")
        
        # Define models with parameter grids
        model_configs = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100],
                    'max_depth': [5, 10, None],
                    'min_samples_split': [2, 5],
                }
            },
            'Logistic Regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'params': {
                    'C': [0.1, 1.0, 10.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear']
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.1, 0.01],
                    'max_depth': [3, 5]
                }
            }
        }
        
        best_score = 0
        
        for name, config in model_configs.items():
            try:
                logger.info(f"Training {name}...")
                
                # Grid search with cross validation
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'],
                    cv=3,
                    scoring='f1',
                    n_jobs=-1
                )
                
                grid_search.fit(X_train, y_train)
                best_model = grid_search.best_estimator_
                
                # Validation predictions
                val_pred = best_model.predict(X_val)
                val_score = f1_score(y_val, val_pred)
                
                self.models[name] = best_model
                
                # Track best model
                if val_score > best_score:
                    best_score = val_score
                    self.best_model = best_model
                    self.best_model_name = name
                
                logger.info(f"{name} - Validation F1: {val_score:.4f}")
                
            except Exception as e:
                logger.error(f"Training {name} failed: {e}")
        
        if self.best_model is None:
            raise RuntimeError("No models were successfully trained!")
        
        logger.info(f"Best model: {self.best_model_name} (F1: {best_score:.4f})")
    
    def evaluate_models(self, X_val, y_val, X_test, y_test):
        """Evaluate all trained models"""
        logger.info("=== Evaluating Models ===")
        
        for name, model in self.models.items():
            try:
                # Validation metrics
                val_pred = model.predict(X_val)
                val_metrics = self._calculate_metrics(y_val, val_pred, model, X_val)
                
                # Test metrics
                test_pred = model.predict(X_test)
                test_metrics = self._calculate_metrics(y_test, test_pred, model, X_test)
                
                self.results[name] = {
                    'val_metrics': val_metrics,
                    'test_metrics': test_metrics
                }
                
                logger.info(f"{name} - Test F1: {test_metrics['f1']:.4f}, Accuracy: {test_metrics['accuracy']:.4f}")
                
            except Exception as e:
                logger.error(f"Evaluation of {name} failed: {e}")
    
    def _calculate_metrics(self, y_true, y_pred, model, X):
        """Calculate comprehensive metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0)
        }
        
        # Add ROC-AUC if model has predict_proba
        try:
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        except Exception as e:
            logger.warning(f"Could not calculate ROC-AUC: {e}")
        
        return metrics
    
    def create_comprehensive_visualizations(self, X_test, y_test):
        """Create visualization plots"""
        if not self.best_model:
            logger.warning("No best model found for visualization")
            return
            
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            
            # Confusion Matrix
            self._plot_confusion_matrix(y_test, self.best_model.predict(X_test), axes[0, 0])
            
            # ROC Curve
            self._plot_roc_curve(y_test, X_test, axes[0, 1])
            
            # Precision-Recall Curve
            self._plot_precision_recall_curve(y_test, X_test, axes[1, 0])
            
            # Threshold Analysis
            if hasattr(self.best_model, 'predict_proba'):
                y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
                self._plot_threshold_analysis(y_test, y_pred_proba, axes[1, 1])
            else:
                axes[1, 1].text(0.5, 0.5, 'Threshold analysis not available\n(model does not support probabilities)', 
                              ha='center', va='center', transform=axes[1, 1].transAxes)
            
            plt.tight_layout()
            plt.savefig('anxiety_prediction_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            logger.info("Visualizations created successfully")
            
        except Exception as e:
            logger.error(f"Visualization creation failed: {e}")
    
    def _plot_confusion_matrix(self, y_true, y_pred, ax):
        """Plot confusion matrix"""
        try:
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues')
            ax.set_title('Confusion Matrix')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
        except Exception as e:
            ax.text(0.5, 0.5, f'Confusion Matrix Error:\n{str(e)}', ha='center', va='center')
    
    def _plot_roc_curve(self, y_true, X_test, ax):
        """Plot ROC curve"""
        try:
            if hasattr(self.best_model, 'predict_proba'):
                y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
                auc_score = roc_auc_score(y_true, y_pred_proba)
                
                ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
                ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
                ax.set_xlabel('False Positive Rate')
                ax.set_ylabel('True Positive Rate')
                ax.set_title('ROC Curve')
                ax.legend()
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'ROC Curve not available\n(model does not support probabilities)', 
                       ha='center', va='center')
        except Exception as e:
            ax.text(0.5, 0.5, f'ROC Curve Error:\n{str(e)}', ha='center', va='center')
    
    def _plot_precision_recall_curve(self, y_true, X_test, ax):
        """Plot precision-recall curve"""
        try:
            if hasattr(self.best_model, 'predict_proba'):
                y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
                
                ax.plot(recall, precision)
                ax.set_xlabel('Recall')
                ax.set_ylabel('Precision')
                ax.set_title('Precision-Recall Curve')
                ax.grid(True, alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'PR Curve not available\n(model does not support probabilities)', 
                       ha='center', va='center')
        except Exception as e:
            ax.text(0.5, 0.5, f'PR Curve Error:\n{str(e)}', ha='center', va='center')
    
    def _plot_threshold_analysis(self, y_true, y_pred_proba, ax):
        """Plot precision, recall, and F1 vs threshold"""
        try:
            thresholds = np.linspace(0, 1, 100)
            precisions, recalls, f1s = [], [], []
            
            for threshold in thresholds:
                y_pred_thresh = (y_pred_proba >= threshold).astype(int)
                
                if len(np.unique(y_pred_thresh)) > 1:
                    prec = precision_score(y_true, y_pred_thresh, zero_division=0)
                    rec = recall_score(y_true, y_pred_thresh, zero_division=0)
                    f1 = f1_score(y_true, y_pred_thresh, zero_division=0)
                else:
                    prec = rec = f1 = 0
                
                precisions.append(prec)
                recalls.append(rec)
                f1s.append(f1)
            
            ax.plot(thresholds, precisions, label='Precision')
            ax.plot(thresholds, recalls, label='Recall')
            ax.plot(thresholds, f1s, label='F1 Score')
            ax.set_xlabel('Threshold')
            ax.set_ylabel('Score')
            ax.set_title('Metrics vs Threshold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Threshold Analysis Error:\n{str(e)}', ha='center', va='center')
    
    def feature_selection(self, X_train, y_train, X_val, y_val, method='rfe', k=20):
        """Perform feature selection to improve model performance"""
        
        logger.info(f"=== Feature Selection using {method.upper()} ===")
        
        if method.lower() == 'univariate':
            selector = SelectKBest(score_func=f_classif, k=min(k, X_train.shape[1]))
        elif method.lower() == 'rfe':
            # Use a simple estimator for RFE
            base_estimator = RandomForestClassifier(n_estimators=50, random_state=self.random_state)
            selector = RFE(base_estimator, n_features_to_select=min(k, X_train.shape[1]))
        else:
            logger.warning(f"Unknown selection method: {method}")
            return X_train, X_val, self.feature_names
        
        try:
            X_train_selected = selector.fit_transform(X_train, y_train)
            X_val_selected = selector.transform(X_val)
            
            # Get selected feature names
            selected_mask = selector.get_support()
            selected_features = [self.feature_names[i] for i in range(len(self.feature_names)) if selected_mask[i]]
            
            logger.info(f"Selected {len(selected_features)} features from {len(self.feature_names)}")
            logger.info(f"Selected features: {selected_features[:10]}...")  # Show first 10
            
            self.feature_selector = selector
            return X_train_selected, X_val_selected, selected_features
            
        except Exception as e:
            logger.error(f"Feature selection failed: {e}")
            return X_train, X_val, self.feature_names
    
    def save_model_artifacts(self, save_dir='model_artifacts'):
        """Save all model artifacts and metadata"""
        
        if not self.is_trained:
            logger.error("Model not trained yet!")
            return
        
        logger.info("=== Saving Model Artifacts ===")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        try:
            # Save best model
            model_filename = f'{save_dir}/anxiety_model_{self.best_model_name.lower().replace(" ", "_")}_{timestamp}.joblib'
            joblib.dump(self.best_model, model_filename)
            logger.info(f"Model saved: {model_filename}")
            
            # Save preprocessing artifacts
            joblib.dump(self.scaler, f'{save_dir}/scaler_{timestamp}.joblib')
            joblib.dump(self.feature_names, f'{save_dir}/feature_names_{timestamp}.joblib')
            
            if self.poly is not None:
                joblib.dump(self.poly, f'{save_dir}/polynomial_features_{timestamp}.joblib')
            
            if self.feature_selector is not None:
                joblib.dump(self.feature_selector, f'{save_dir}/feature_selector_{timestamp}.joblib')
            
            # Save metadata
            metadata = {
                'best_model_name': self.best_model_name,
                'timestamp': timestamp,
                'feature_count': len(self.feature_names),
                'model_performance': self.results[self.best_model_name]['test_metrics'] if self.results else {},
                'random_state': self.random_state
            }
            
            joblib.dump(metadata, f'{save_dir}/metadata_{timestamp}.joblib')
            logger.info(f"Artifacts saved in directory: {save_dir}")
            
        except Exception as e:
            logger.error(f"Failed to save artifacts: {e}")
    
    def create_prediction_function(self):
        """Create a standalone prediction function"""
        
        if not self.is_trained:
            logger.error("Model not trained yet!")
            return None
        
        model = self.best_model
        scaler = self.scaler
        feature_names = self.feature_names
        poly = self.poly
        feature_selector = self.feature_selector
        
        def predict_anxiety(data_dict):
            """
            Predict anxiety for new data
            
            Args:
                data_dict: Dictionary with keys: Boredom, Engagement, Confusion, Frustration
                
            Returns:
                Dictionary with prediction, probability, and confidence
            """
            try:
                # Create DataFrame
                df = pd.DataFrame([data_dict])
                
                # Feature engineering (same as training)
                features_base = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
                
                # Basic interactions
                df['Confusion_Frustration_Sum'] = df['Confusion'] + df['Frustration']
                df['Confusion_Frustration_Product'] = df['Confusion'] * df['Frustration']
                df['Boredom_Confusion_Product'] = df['Boredom'] * df['Confusion']
                df['Low_Engagement_High_Confusion'] = ((df['Engagement'] <= 1) & (df['Confusion'] >= 2)).astype(int)
                df['High_Boredom_Low_Engagement'] = ((df['Boredom'] >= 2) & (df['Engagement'] <= 1)).astype(int)
                
                # Emotional features
                df['Total_Negative_Emotion'] = df['Boredom'] + df['Confusion'] + df['Frustration']
                df['Engagement_vs_Negative_Ratio'] = df['Engagement'] / (df['Total_Negative_Emotion'] + 1)
                df['Emotional_Balance'] = df['Engagement'] - df['Total_Negative_Emotion']
                df['Emotional_Volatility'] = df[features_base].std(axis=1)
                
                # Dominant emotion
                emotions_array = df[features_base].values
                df['Dominant_Emotion_Value'] = np.max(emotions_array, axis=1)
                df['Dominant_Emotion_Index'] = np.argmax(emotions_array, axis=1)
                df['Is_Engagement_Dominant'] = (df['Dominant_Emotion_Index'] == 1).astype(int)
                
                # Statistical features
                df['Emotion_Mean'] = df[features_base].mean(axis=1)
                df['Emotion_Variance'] = df[features_base].var(axis=1)
                df['Emotion_Range'] = df[features_base].max(axis=1) - df[features_base].min(axis=1)
                df['Emotion_Skewness'] = df[features_base].apply(
                    lambda x: stats.skew(x) if len(x.dropna()) > 1 else 0, axis=1)
                df['Emotion_Kurtosis'] = df[features_base].apply(
                    lambda x: stats.kurtosis(x) if len(x.dropna()) > 1 else 0, axis=1)
                
                # Polynomial features
                if poly is not None:
                    poly_features_new = poly.transform(df[features_base])
                    poly_feature_names = poly.get_feature_names_out(features_base)
                    for i, name in enumerate(poly_feature_names):
                        if name not in features_base:
                            df[f'poly_{name}'] = poly_features_new[:, i]
                
                # Threshold features
                df['High_Confusion'] = (df['Confusion'] >= 2).astype(int)
                df['High_Frustration'] = (df['Frustration'] >= 2).astype(int)
                df['Low_Engagement'] = (df['Engagement'] <= 1).astype(int)
                df['High_Boredom'] = (df['Boredom'] >= 2).astype(int)
                
                # Complex patterns
                df['Anxiety_Pattern_1'] = ((df['Confusion'] >= 1) & (df['Frustration'] >= 1)).astype(int)
                df['Anxiety_Pattern_2'] = ((df['Confusion'] >= 2) | (df['Frustration'] >= 2)).astype(int)
                df['Flow_State'] = ((df['Engagement'] >= 2) & (df['Confusion'] <= 1) & 
                                   (df['Frustration'] <= 1) & (df['Boredom'] <= 1)).astype(int)
                
                # Handle missing values
                for col in df.columns:
                    if df[col].isna().any():
                        df[col].fillna(0, inplace=True)
                
                # Select features and scale
                X_new = df[feature_names]
                X_new_scaled = scaler.transform(X_new)
                
                # Feature selection (if used)
                if feature_selector is not None:
                    X_new_scaled = feature_selector.transform(X_new_scaled)
                
                # Make prediction
                prediction = model.predict(X_new_scaled)[0]
                
                # Get probability if available
                try:
                    proba = model.predict_proba(X_new_scaled)[0]
                    prob_anxiety = proba[1]
                    confidence = 'High' if max(proba) > 0.8 else 'Medium' if max(proba) > 0.6 else 'Low'
                except:
                    prob_anxiety = None
                    confidence = 'N/A'
                
                return {
                    'prediction': int(prediction),
                    'prediction_label': 'Anxiety' if prediction == 1 else 'No Anxiety',
                    'probability': float(prob_anxiety) if prob_anxiety is not None else None,
                    'confidence': confidence,
                    'model_used': model.__class__.__name__
                }
                
            except Exception as e:
                return {
                    'prediction': None,
                    'prediction_label': None,
                    'probability': None,
                    'confidence': 'Error',
                    'error': str(e)
                }
        
        return predict_anxiety
    
    def fit(self, dataset_folder_path='your_data_file.csv', use_feature_selection=True, selection_method='rfe'):
        """Complete training pipeline"""
        
        logger.info("=== Starting Anxiety Prediction Model Training ===")
        
        try:
            # Load data
            train_files, validate_files, test_files = self.load_file_lists()
            df = self.load_data_from_files(dataset_folder_path, train_files, validate_files, test_files)
            
            # Feature engineering
            df, feature_names = self.enhanced_feature_engineering(df)
            self.feature_names = feature_names
            
            # Split data
            train_df, validate_df, test_df = self.train_validate_test_split(df, train_files, validate_files, test_files)
            
            # Prepare features and targets
            X_train = train_df[feature_names].values
            y_train = train_df['Anxiety'].values
            X_val = validate_df[feature_names].values
            y_val = validate_df['Anxiety'].values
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
            
            # Feature selection (optional)
            if use_feature_selection:
                X_train_scaled, X_val_scaled, selected_features = self.feature_selection(
                    X_train_scaled, y_train, X_val_scaled, y_val, method=selection_method
                )
                self.feature_names = selected_features
                X_test_scaled = self.feature_selector.transform(X_test_scaled)
            
            logger.info(f"Final dataset shape: Train {X_train_scaled.shape}, Val {X_val_scaled.shape}, Test {X_test_scaled.shape}")
            
            # Train models
            self.train_models(X_train_scaled, y_train, X_val_scaled, y_val)
            
            # Evaluate models
            self.evaluate_models(X_val_scaled, y_val, X_test_scaled, y_test)
            
            # Create visualizations
            self.create_comprehensive_visualizations(X_test_scaled, y_test)
            
            # Mark as trained
            self.is_trained = True
            
            # Print final results
            if self.best_model_name and self.results:
                best_results = self.results[self.best_model_name]['test_metrics']
                logger.info(f"\n=== Training Complete ===")
                logger.info(f"Best Model: {self.best_model_name}")
                logger.info(f"Test Performance:")
                logger.info(f"  Accuracy: {best_results['accuracy']:.4f}")
                logger.info(f"  F1 Score: {best_results['f1']:.4f}")
                logger.info(f"  Precision: {best_results['precision']:.4f}")
                logger.info(f"  Recall: {best_results['recall']:.4f}")
                if best_results.get('roc_auc'):
                    logger.info(f"  ROC-AUC: {best_results['roc_auc']:.4f}")
            
            return self
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
    
    def predict_single(self, boredom, engagement, confusion, frustration):
        """Convenient method for single predictions"""
        
        if not self.is_trained:
            raise ValueError("Model not trained yet! Call fit() first.")
        
        predict_fn = self.create_prediction_function()
        return predict_fn({
            'Boredom': boredom,
            'Engagement': engagement,
            'Confusion': confusion,
            'Frustration': frustration
        })


def main():
    """Main execution function"""
    
    # Create predictor
    predictor = AnxietyPredictor(random_state=42)
    
    # UPDATE THIS PATH to match your dataset folder or CSV file
    dataset_path = "dataset"  # Change this to your actual path
    
    # Check if path exists
    if not os.path.exists(dataset_path):
        logger.error(f"Dataset path does not exist: {dataset_path}")
        logger.info("Please update the dataset_path variable to point to your CSV file or dataset folder")
        return
    
    try:
        # Train the model
        predictor.fit(
            dataset_folder_path=dataset_path,
            use_feature_selection=True,
            selection_method='rfe'
        )
        
        # Save model
        predictor.save_model_artifacts()
        
        # Test predictions
        test_cases = [
            {'Boredom': 0, 'Engagement': 3, 'Confusion': 0, 'Frustration': 0},
            {'Boredom': 1, 'Engagement': 1, 'Confusion': 2, 'Frustration': 1},
            {'Boredom': 2, 'Engagement': 0, 'Confusion': 1, 'Frustration': 2},
        ]
        
        print("\n=== Test Predictions ===")
        for i, case in enumerate(test_cases, 1):
            result = predictor.predict_single(**case)
            print(f"Test {i}: {case} -> {result['prediction_label']} (Confidence: {result['confidence']})")
            
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        logger.info("Please check your data format and file paths")


if __name__ == "__main__":
    main()