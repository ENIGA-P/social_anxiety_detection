import pandas as pd
import numpy as np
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
import os
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class AnxietyPredictor:
    """Enhanced Anxiety Prediction Pipeline with improved features and robustness"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = ""
        self.scaler = None
        self.feature_selector = None
        self.poly = None
        self.feature_names = []
        self.is_trained = False
        
        # Set random seeds for reproducibility
        np.random.seed(random_state)
    
    def load_data_from_files(self, dataset_folder_path, train_files, validate_files, test_files):
        """Load data from folder structure"""
        
        logger.info("=== Loading Data ===")
        
        try:
            if not os.path.exists(dataset_folder_path):
                raise FileNotFoundError(f"Dataset folder not found: {dataset_folder_path}")
            files_in_folder = os.listdir(dataset_folder_path)
            csv_files = [f for f in files_in_folder if f.lower().endswith('.csv')]
            excel_files = [f for f in files_in_folder if f.lower().endswith(('.xlsx', '.xls'))]
            df = None
            if csv_files:
                csv_path = os.path.join(dataset_folder_path, csv_files[0])
                df = pd.read_csv(csv_path)
                logger.info(f"Loaded CSV: {csv_files[0]} with shape {df.shape}")
            elif excel_files:
                excel_path = os.path.join(dataset_folder_path, excel_files[0])
                df = pd.read_excel(excel_path)
                logger.info(f"Loaded Excel: {excel_files[0]} with shape {df.shape}")
            else:
                raise FileNotFoundError("No CSV or Excel files found") 
        except Exception as e:
            logger.warning(f"Could not load data: {e}")
            logger.info("Creating synthetic data...")
            df = self._create_synthetic_data(train_files, validate_files, test_files)
            return df        
        required_cols = ['ClipID', 'Boredom', 'Engagement', 'Confusion', 'Frustration']
        missing_cols = [col for col in required_cols if col not in df.columns]
    
        if missing_cols:
            logger.warning(f"Missing columns: {missing_cols}")
        
        # Try to map similar column names
            for missing_col in missing_cols:
                for col in df.columns:
                    if missing_col.lower() in col.lower():
                        df = df.rename(columns={col: missing_col})
                        logger.info(f"Mapped {col} -> {missing_col}")
                        missing_cols.remove(missing_col)
                        break
        
        # Create ClipID if still missing
            if 'ClipID' in missing_cols:
                df['ClipID'] = [f"clip_{i:04d}" for i in range(len(df))]
                missing_cols.remove('ClipID')
        
            if missing_cols:
                raise ValueError(f"Still missing columns: {missing_cols}")
    
        logger.info(f"Data loaded successfully: {df.shape}")
        return df
    
    def _create_synthetic_data(self, train_files, validate_files, test_files):
        """Create realistic synthetic data for demonstration purposes"""
        
        all_files = train_files + validate_files + test_files
        n_samples = len(all_files)
        
        # Set seed for reproducible synthetic data
        np.random.seed(self.random_state)
        
        # Create correlated emotional states (more realistic)
        # High confusion often correlates with frustration
        # Low engagement might correlate with boredom
        
        confusion = np.random.choice([0, 1, 2, 3], n_samples, p=[0.4, 0.3, 0.2, 0.1])
        frustration = np.where(confusion > 1, 
                              np.random.choice([1, 2, 3], n_samples, p=[0.5, 0.3, 0.2]),
                              np.random.choice([0, 1, 2], n_samples, p=[0.6, 0.3, 0.1]))
        
        engagement = 3 - np.random.poisson(1.5, n_samples)  # Generally higher engagement
        engagement = np.clip(engagement, 0, 3)
        
        boredom = np.where(engagement < 2,
                          np.random.choice([1, 2, 3], n_samples, p=[0.5, 0.3, 0.2]),
                          np.random.choice([0, 1], n_samples, p=[0.7, 0.3]))
        
        # Add some realistic missing values (5-10%)
        for arr in [confusion, frustration, engagement, boredom]:
            mask = np.random.random(n_samples) < 0.07  # 7% missing
            arr[mask] = np.nan
        
        data = {
            'ClipID': all_files,
            'Boredom': boredom,
            'Engagement': engagement,
            'Confusion': confusion,
            'Frustration': frustration
        }
        
        df = pd.DataFrame(data)
        logger.info("Created realistic synthetic dataset for demonstration")
        return df
    
    def load_file_lists(self):
        """Load predefined file lists - can be expanded to read from files"""
        
        # Enhanced with more realistic file distributions
        train_files = [
            '1100011002.avi', '1100011003.avi', '1100011004.avi', '1100011005.avi',
            '1100011006.avi', '1100011007.avi', '1100011008.avi', '1100011009.avi',
            '1100011010.avi', '1100011011.avi', '1100011012.avi', '1100011013.avi',
            '1100011014.avi', '1100011015.avi', '1100011016.avi', '1100011017.avi',
            '1100011018.avi', '1100011019.avi', '1100011020.avi', '1100011021.avi',
            '1100011022.avi', '1100011023.avi', '1100011025.avi', '1100011026.avi',
            '1100011027.avi', '1100011028.avi', '1100011029.avi', '1100011031.avi',
            '1100011032.avi', '1100011034.avi', '1100011035.avi', '1100011037.avi',
            '1100011038.avi', '1100011040.avi', '1100011046.avi', '1100011047.avi',
            '1100011048.avi', '1100011049.avi', '1100011050.avi', '1100011051.avi',
            '1100012001.avi', '1100012003.avi', '1100012007.avi', '1100012008.avi',
            '1100012009.avi', '1100012010.avi', '1100012011.avi', '1100012013.avi',
            '1100021001.avi', '1100021003.avi', '1100021015.avi', '1100021038.avi',
            '1100022001.avi', '1100022002.avi', '1100022003.avi', '1100022004.avi'
        ]
        
        validate_files = [
            '4000221001.avi', '4000221002.avi', '4000221006.avi', '4000221008.avi',
            '4000221009.avi', '4000221010.avi', '4000221011.avi', '4000221013.avi',
            '4000221014.avi', '4000221015.avi', '4000221016.avi', '4000221017.avi'
        ]
        
        test_files = [
            '5000441001.avi', '5000441002.avi', '5000441003.avi', '5000441005.avi',
            '5000441006.avi', '5000441007.avi', '5000441008.avi', '5000441009.avi',
            '5000441010.avi', '5000441011.avi', '5000441012.avi', '5000441013.avi'
        ]
        
        return train_files, validate_files, test_files
    
    def enhanced_feature_engineering(self, df):
        """Advanced feature engineering with domain knowledge"""
        
        logger.info("=== Enhanced Feature Engineering ===")
        
        # Original features
        features_base = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
        
        # Handle missing values with advanced imputation
        logger.info("Handling missing values...")
        for feature in features_base:
            missing_count = df[feature].isna().sum()
            if missing_count > 0:
                logger.info(f"  {feature}: {missing_count} missing values")
                # Use median for base features
                median_val = df[feature].median()
                df[feature].fillna(median_val, inplace=True)
        
        # 1. Basic interaction features
        df['Confusion_Frustration_Sum'] = df['Confusion'] + df['Frustration']
        df['Confusion_Frustration_Product'] = df['Confusion'] * df['Frustration']
        df['Boredom_Confusion_Product'] = df['Boredom'] * df['Confusion']
        df['Low_Engagement_High_Confusion'] = ((df['Engagement'] <= 1) & (df['Confusion'] >= 2)).astype(int)
        df['High_Boredom_Low_Engagement'] = ((df['Boredom'] >= 2) & (df['Engagement'] <= 1)).astype(int)
        
        # 2. Emotional intensity and balance features
        df['Total_Negative_Emotion'] = df['Boredom'] + df['Confusion'] + df['Frustration']
        df['Engagement_vs_Negative_Ratio'] = df['Engagement'] / (df['Total_Negative_Emotion'] + 1)
        df['Emotional_Balance'] = df['Engagement'] - df['Total_Negative_Emotion']
        df['Emotional_Volatility'] = df[features_base].std(axis=1)
        
        # 3. Dominant emotion features
        emotions_array = df[features_base].values
        df['Dominant_Emotion_Value'] = np.max(emotions_array, axis=1)
        df['Dominant_Emotion_Index'] = np.argmax(emotions_array, axis=1)
        df['Is_Engagement_Dominant'] = (df['Dominant_Emotion_Index'] == 1).astype(int)
        
        # 4. Statistical features
        df['Emotion_Mean'] = df[features_base].mean(axis=1)
        df['Emotion_Variance'] = df[features_base].var(axis=1)
        df['Emotion_Range'] = df[features_base].max(axis=1) - df[features_base].min(axis=1)
        df['Emotion_Skewness'] = df[features_base].apply(
            lambda x: stats.skew(x) if len(x.dropna()) > 1 else 0, axis=1)
        df['Emotion_Kurtosis'] = df[features_base].apply(
            lambda x: stats.kurtosis(x) if len(x.dropna()) > 1 else 0, axis=1)
        
        # 5. Polynomial features (selective)
        poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
        poly_features = poly.fit_transform(df[features_base])
        poly_feature_names = poly.get_feature_names_out(features_base)
        
        # Only add polynomial features that aren't already in base features
        for i, name in enumerate(poly_feature_names):
            if name not in features_base:
                df[f'poly_{name}'] = poly_features[:, i]
        
        # 6. Threshold-based features
        df['High_Confusion'] = (df['Confusion'] >= 2).astype(int)
        df['High_Frustration'] = (df['Frustration'] >= 2).astype(int)
        df['Low_Engagement'] = (df['Engagement'] <= 1).astype(int)
        df['High_Boredom'] = (df['Boredom'] >= 2).astype(int)
        
        # 7. Complex interaction patterns
        df['Anxiety_Pattern_1'] = ((df['Confusion'] >= 1) & (df['Frustration'] >= 1)).astype(int)
        df['Anxiety_Pattern_2'] = ((df['Confusion'] >= 2) | (df['Frustration'] >= 2)).astype(int)
        df['Flow_State'] = ((df['Engagement'] >= 2) & (df['Confusion'] <= 1) & 
                           (df['Frustration'] <= 1) & (df['Boredom'] <= 1)).astype(int)
        
        # Handle any remaining NaN values in derived features
        for col in df.columns:
            if col not in ['ClipID'] and df[col].isna().any():
                if df[col].dtype in ['float64', 'int64']:
                    df[col].fillna(df[col].median() if df[col].dtype == 'float64' else 0, inplace=True)
        
        # Define target variable (improved definition)
        # Anxiety = 1 if moderate to high confusion OR frustration
        df['Anxiety'] = ((df['Confusion'] >= 1) | (df['Frustration'] >= 1)).astype(int)
        
        # Feature selection - exclude ID and target
        feature_cols = [col for col in df.columns if col not in ['ClipID', 'Anxiety']]
        
        logger.info(f"Feature Engineering Summary:")
        logger.info(f"  - Total features created: {len(feature_cols)}")
        logger.info(f"  - Base features: {len(features_base)}")
        logger.info(f"  - Derived features: {len(feature_cols) - len(features_base)}")
        logger.info(f"  - Target variable (Anxiety) distribution:")
        anxiety_dist = df['Anxiety'].value_counts().to_dict()
        for k, v in anxiety_dist.items():
            logger.info(f"    Class {k}: {v} samples ({v/len(df)*100:.1f}%)")
        
        # Final validation
        nan_count = df[feature_cols].isna().sum().sum()
        if nan_count > 0:
            logger.warning(f"Remaining NaN values: {nan_count}")
        else:
            logger.info("✓ No missing values in engineered features")
        
        self.poly = poly
        return df, feature_cols
    
    def train_validate_test_split(self, df, train_files, validate_files, test_files):
        """Enhanced data splitting with validation"""
        
        logger.info("=== Data Splitting ===")
        
        train_df = df[df['ClipID'].isin(train_files)].copy()
        validate_df = df[df['ClipID'].isin(validate_files)].copy()
        test_df = df[df['ClipID'].isin(test_files)].copy()
        
        logger.info(f"Data split sizes:")
        logger.info(f"  Training: {len(train_df)} samples")
        logger.info(f"  Validation: {len(validate_df)} samples")
        logger.info(f"  Test: {len(test_df)} samples")
        logger.info(f"  Total: {len(train_df) + len(validate_df) + len(test_df)} samples")
        
        # Validate splits have both classes
        for name, split_df in [('Train', train_df), ('Validation', validate_df), ('Test', test_df)]:
            dist = split_df['Anxiety'].value_counts().to_dict()
            logger.info(f"  {name} - Anxiety distribution: {dist}")
            if len(dist) < 2:
                logger.warning(f"WARNING: {name} set contains only one class!")
        
        return train_df, validate_df, test_df
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Enhanced model training with more algorithms and better hyperparameter tuning"""
        
        logger.info("=== Model Training and Optimization ===")
        
        # Validate inputs
        unique_classes = np.unique(y_train)
        logger.info(f"Training classes: {unique_classes}")
        
        if len(unique_classes) < 2:
            logger.error("Cannot train classifiers - only one class present!")
            return {}
        
        # Cross-validation setup
        min_class_count = min(np.bincount(y_train))
        n_splits = min(5, min_class_count)
        
        if n_splits < 2:
            logger.warning("Using validation split instead of cross-validation")
            cv = None
        else:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        
        # Class weights for imbalanced data
        class_weights = compute_class_weight('balanced', classes=unique_classes, y=y_train)
        class_weight_dict = dict(zip(unique_classes, class_weights))
        logger.info(f"Class weights: {class_weight_dict}")
        
        models = {}
        
        # Model configurations
        model_configs = {
            'Random Forest': {
                'model': RandomForestClassifier(random_state=self.random_state, class_weight='balanced', n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [None, 10, 20, 30],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            },
            'Histogram Gradient Boosting': {
                'model': HistGradientBoostingClassifier(random_state=self.random_state, class_weight='balanced'),
                'params': {
                    'learning_rate': [0.05, 0.1, 0.2],
                    'max_iter': [100, 200, 300],
                    'max_depth': [3, 5, 7, 10],
                    'max_leaf_nodes': [15, 31, 63]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(random_state=self.random_state),
                'params': {
                    'learning_rate': [0.05, 0.1, 0.2],
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5, 7],
                    'subsample': [0.8, 0.9, 1.0]
                }
            },
            'Logistic Regression': {
                'model': LogisticRegression(random_state=self.random_state, class_weight='balanced', max_iter=1000),
                'params': {
                    'C': [0.01, 0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            'SVM': {
                'model': SVC(random_state=self.random_state, class_weight='balanced', probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear'],
                    'gamma': ['scale', 'auto']
                }
            },
            'Naive Bayes': {
                'model': GaussianNB(),
                'params': {
                    'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6]
                }
            }
        }
        
        # Train each model
        for name, config in model_configs.items():
            logger.info(f"Training {name}...")
            try:
                model = config['model']
                param_grid = config['params']
                
                if cv is not None and len(param_grid) > 0:
                    # Use RandomizedSearchCV for efficiency with large parameter spaces
                    if len(list(param_grid.values())[0]) > 3:
                        search = RandomizedSearchCV(
                            model, param_grid, cv=cv, scoring='f1', 
                            n_iter=20, random_state=self.random_state, n_jobs=-1
                        )
                    else:
                        search = GridSearchCV(
                            model, param_grid, cv=cv, scoring='f1', n_jobs=-1
                        )
                    
                    search.fit(X_train, y_train)
                    models[name] = search.best_estimator_
                    
                    # Log performance
                    val_score = models[name].score(X_val, y_val)
                    logger.info(f"  {name} - CV Score: {search.best_score_:.4f}, Val Score: {val_score:.4f}")
                    
                else:
                    # Simple training without hyperparameter tuning
                    model.fit(X_train, y_train)
                    models[name] = model
                    val_score = model.score(X_val, y_val)
                    logger.info(f"  {name} - Val Score: {val_score:.4f}")
                    
            except Exception as e:
                logger.error(f"  {name} training failed: {e}")
                continue
        
        # Create ensemble if we have multiple models
        if len(models) >= 2:
            logger.info("Training Ensemble Model...")
            try:
                # Select top 3 models based on validation performance
                model_scores = {}
                for name, model in models.items():
                    score = model.score(X_val, y_val)
                    model_scores[name] = score
                
                top_models = sorted(model_scores.items(), key=lambda x: x[1], reverse=True)[:3]
                estimators = [(name.lower().replace(' ', '_'), models[name]) for name, _ in top_models]
                
                ensemble = VotingClassifier(estimators=estimators, voting='soft')
                ensemble.fit(X_train, y_train)
                models['Ensemble'] = ensemble
                
                val_score = ensemble.score(X_val, y_val)
                logger.info(f"  Ensemble - Val Score: {val_score:.4f}")
                
            except Exception as e:
                logger.error(f"  Ensemble training failed: {e}")
        
        logger.info(f"Successfully trained {len(models)} models")
        self.models = models
        return models
    
    def evaluate_models(self, X_val, y_val, X_test, y_test):
        """Comprehensive model evaluation with multiple metrics"""
        
        logger.info("=== Model Evaluation ===")
        
        if not self.models:
            logger.error("No models to evaluate!")
            return {}, None, ""
        
        results = {}
        best_score = 0
        best_model = None
        best_model_name = ""
        
        # Evaluation metrics
        for name, model in self.models.items():
            logger.info(f"\n{name} Evaluation:")
            
            try:
                # Predictions
                y_val_pred = model.predict(X_val)
                y_test_pred = model.predict(X_test)
                
                # Probabilities (if available)
                try:
                    y_val_pred_proba = model.predict_proba(X_val)[:, 1]
                    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
                except:
                    y_val_pred_proba = None
                    y_test_pred_proba = None
                
                # Calculate metrics
                val_metrics = self._calculate_metrics(y_val, y_val_pred, y_val_pred_proba)
                test_metrics = self._calculate_metrics(y_test, y_test_pred, y_test_pred_proba)
                
                # Log results
                logger.info(f"  Validation - Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1']:.4f}, AUC: {val_metrics.get('roc_auc', 'N/A')}")
                logger.info(f"  Test - Acc: {test_metrics['accuracy']:.4f}, F1: {test_metrics['f1']:.4f}, AUC: {test_metrics.get('roc_auc', 'N/A')}")
                
                # Store results
                results[name] = {
                    'val_metrics': val_metrics,
                    'test_metrics': test_metrics,
                    'y_val_pred': y_val_pred,
                    'y_test_pred': y_test_pred,
                    'y_val_pred_proba': y_val_pred_proba,
                    'y_test_pred_proba': y_test_pred_proba
                }
                
                # Track best model (based on validation F1 score)
                if val_metrics['f1'] > best_score:
                    best_score = val_metrics['f1']
                    best_model = model
                    best_model_name = name
                    
            except Exception as e:
                logger.error(f"  {name} evaluation failed: {e}")
        
        if best_model_name:
            logger.info(f"\nBest Model: {best_model_name} (Val F1: {best_score:.4f})")
        
        self.results = results
        self.best_model = best_model
        self.best_model_name = best_model_name
        
        return results, best_model, best_model_name
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """Calculate comprehensive evaluation metrics"""
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'mcc': matthews_corrcoef(y_true, y_pred)
        }
        
        if y_pred_proba is not None and len(np.unique(y_true)) > 1:
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            except:
                metrics['roc_auc'] = None
        
        return metrics
    
    def create_comprehensive_visualizations(self, X_test, y_test):
        """Create detailed visualizations for model analysis"""
        
        if not self.results or not self.best_model_name:
            logger.warning("No results available for visualization!")
            return
        
        logger.info(f"Creating visualizations for {self.best_model_name}...")
        
        best_results = self.results[self.best_model_name]
        y_pred = best_results['y_test_pred']
        y_pred_proba = best_results['y_test_pred_proba']
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Model Analysis: {self.best_model_name}', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
        axes[0,0].set_title('Confusion Matrix')
        axes[0,0].set_xlabel('Predicted')
        axes[0,0].set_ylabel('Actual')
        
        # 2. Feature Importance
        self._plot_feature_importance(axes[0,1])
        
        # 3. ROC Curve
        if y_pred_proba is not None:
            self._plot_roc_curve(y_test, y_pred_proba, axes[0,2])
        else:
            axes[0,2].text(0.5, 0.5, 'ROC Curve\nNot Available', ha='center', va='center')
            axes[0,2].set_title('ROC Curve')
        
        # 4. Precision-Recall Curve
        if y_pred_proba is not None:
            self._plot_precision_recall_curve(y_test, y_pred_proba, axes[1,0])
        else:
            axes[1,0].text(0.5, 0.5, 'PR Curve\nNot Available', ha='center', va='center')
            axes[1,0].set_title('Precision-Recall Curve')
        
        # 5. Model Comparison
        self._plot_model_comparison(axes[1,1])
        
        # 6. Prediction Distribution
        if y_pred_proba is not None:
            self._plot_prediction_distribution(y_test, y_pred_proba, axes[1,2])
        else:
            axes[1,2].text(0.5, 0.5, 'Prediction Distribution\nNot Available', ha='center', va='center')
            axes[1,2].set_title('Prediction Distribution')
        
        plt.tight_layout()
        plt.show()
        
        # Additional detailed plots
        self._create_detailed_analysis_plots(X_test, y_test, y_pred, y_pred_proba)
    
    def _plot_feature_importance(self, ax):
        """Plot feature importance for the best model"""
        try:
            model = self.best_model
            
            # Get feature importances
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances = np.abs(model.coef_[0])
            elif self.best_model_name == 'Ensemble':
                # Try to get from first tree-based estimator
                for name, estimator in model.named_estimators_.items():
                    if hasattr(estimator, 'feature_importances_'):
                        importances = estimator.feature_importances_
                        break
                else:
                    importances = None
            else:
                importances = None
            
            if importances is not None:
                # Get top 15 features
                indices = np.argsort(importances)[::-1][:15]
                top_importances = importances[indices]
                top_features = [self.feature_names[i] for i in indices]
                
                # Create horizontal bar plot
                y_pos = np.arange(len(top_features))
                ax.barh(y_pos, top_importances)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(top_features)
                ax.invert_yaxis()
                ax.set_xlabel('Importance')
                ax.set_title('Top 15 Feature Importances')
            else:
                ax.text(0.5, 0.5, 'Feature Importance\nNot Available', ha='center', va='center')
                ax.set_title('Feature Importance')
                
        except Exception as e:
            ax.text(0.5, 0.5, f'Feature Importance\nError: {str(e)[:30]}...', ha='center', va='center')
            ax.set_title('Feature Importance')
    
    def _plot_roc_curve(self, y_true, y_pred_proba, ax):
        """Plot ROC curve"""
        try:
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            auc_score = roc_auc_score(y_true, y_pred_proba)
            
            ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})', linewidth=2)
            ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title('ROC Curve')
            ax.legend()
            ax.grid(True, alpha=0.3)
        except Exception as e:
            ax.text(0.5, 0.5, f'ROC Curve Error:\n{str(e)}', ha='center', va='center')
    
    def _plot_precision_recall_curve(self, y_true, y_pred_proba, ax):
        """Plot Precision-Recall curve"""
        try:
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
            avg_precision = np.trapz(precision, recall)
            
            ax.plot(recall, precision, label=f'PR Curve (AP = {avg_precision:.3f})', linewidth=2)
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title('Precision-Recall Curve')
            ax.legend()
            ax.grid(True, alpha=0.3)
        except Exception as e:
            ax.text(0.5, 0.5, f'PR Curve Error:\n{str(e)}', ha='center', va='center')
    
    def _plot_model_comparison(self, ax):
        """Plot comparison of all models"""
        try:
            model_names = []
            f1_scores = []
            accuracies = []
            
            for name, result in self.results.items():
                model_names.append(name)
                f1_scores.append(result['test_metrics']['f1'])
                accuracies.append(result['test_metrics']['accuracy'])
            
            x = np.arange(len(model_names))
            width = 0.35
            
            ax.bar(x - width/2, f1_scores, width, label='F1 Score', alpha=0.8)
            ax.bar(x + width/2, accuracies, width, label='Accuracy', alpha=0.8)
            
            ax.set_xlabel('Models')
            ax.set_ylabel('Score')
            ax.set_title('Model Performance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(model_names, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Comparison Error:\n{str(e)}', ha='center', va='center')
    
    def _plot_prediction_distribution(self, y_true, y_pred_proba, ax):
        """Plot distribution of prediction probabilities"""
        try:
            ax.hist(y_pred_proba[y_true==0], bins=20, alpha=0.7, label='No Anxiety', density=True)
            ax.hist(y_pred_proba[y_true==1], bins=20, alpha=0.7, label='Anxiety', density=True)
            ax.set_xlabel('Predicted Probability')
            ax.set_ylabel('Density')
            ax.set_title('Prediction Probability Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3)
        except Exception as e:
            ax.text(0.5, 0.5, f'Distribution Error:\n{str(e)}', ha='center', va='center')
    
    def _create_detailed_analysis_plots(self, X_test, y_test, y_pred, y_pred_proba):
        """Create additional detailed analysis plots"""
        
        # Learning curves (if we have cross-validation results)
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Error analysis
        if y_pred_proba is not None:
            # Calibration plot
            self._plot_calibration_curve(y_test, y_pred_proba, axes[0])
            
            # Threshold analysis
            self._plot_threshold_analysis(y_test, y_pred_proba, axes[1])
        else:
            axes[0].text(0.5, 0.5, 'Calibration Plot\nNot Available', ha='center', va='center')
            axes[1].text(0.5, 0.5, 'Threshold Analysis\nNot Available', ha='center', va='center')
        
        plt.tight_layout()
        plt.show()
    
    def _plot_calibration_curve(self, y_true, y_pred_proba, ax):
        """Plot calibration curve to assess probability calibration"""
        try:
            from sklearn.calibration import calibration_curve
            
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_pred_proba, n_bins=10, normalize=False
            )
            
            ax.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
            ax.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
            ax.set_xlabel('Mean Predicted Probability')
            ax.set_ylabel('Fraction of Positives')
            ax.set_title('Calibration Plot (Reliability Curve)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        except Exception as e:
            ax.text(0.5, 0.5, f'Calibration Error:\n{str(e)}', ha='center', va='center')
    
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
    
    # UPDATE THIS PATH to match your dataset folder
    dataset_folder = "./dataset"  # Change this to your actual path
    
    # Train the model
    predictor.fit(
        dataset_folder_path=dataset_folder,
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
        print(f"Test {i}: {case} -> {result['prediction_label']}")

if __name__ == "__main__":
    main()