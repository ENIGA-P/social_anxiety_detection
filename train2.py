import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
from sklearn.utils.class_weight import compute_class_weight
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load your actual data files
def load_data_from_files(data_file_path, train_files, validate_files, test_files):
    """
    Load data from your actual dataset files
    Assumes you have a main data file with ClipID, Boredom, Engagement, Confusion, Frustration
    """
    # Load main dataset
    try:
        df = pd.read_csv(data_file_path)
        print(f"Loaded data with shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
    except FileNotFoundError:
        print(f"Data file not found at {data_file_path}")
        print("Creating sample data based on your file lists...")
        # Create sample data using your file lists
        all_files = train_files + validate_files + test_files
        
        # Generate synthetic data for demonstration
        np.random.seed(42)
        data = {
            'ClipID': all_files,
            'Boredom': np.random.randint(0, 4, len(all_files)),
            'Engagement': np.random.randint(0, 4, len(all_files)),
            'Confusion': np.random.randint(0, 4, len(all_files)),
            'Frustration': np.random.randint(0, 4, len(all_files))
        }
        df = pd.DataFrame(data)
        print("Created synthetic dataset for demonstration")
    
    return df

# Load file lists from your documents
def load_file_lists():
    """Load the train, validation, and test file lists"""
    
    # Training files (document 2 - first few as example)
    train_files = ['1100011002.avi', '1100011003.avi', '1100011004.avi', '1100011005.avi',
 '1100011006.avi', '1100011007.avi', '1100011008.avi', '1100011009.avi',
 '1100011010.avi', '1100011011.avi', '1100011012.avi', '1100011013.avi',
 '1100011014.avi', '1100011015.avi', '1100011016.avi', '1100011017.avi',
 '1100011018.avi', '1100011019.avi', '1100011020.avi', '1100011021.avi',
 '1100011022.avi', '1100011023.avi', '1100011025.avi', '1100011026.avi',
 '1100011027.avi', '1100011028.avi', '1100011029.avi', '1100011031.avi',
 '1100011032.avi', '1100011034.avi', '1100011035.avi', '1100011037.avi',
 '1100011038.avi', '1100011040.avi', '1100011046.avi', '1100011047.avi',
 '1100011048.avi', '1100011049.avi', '1100011050.avi', '1100011051.avi',
 '1100011052.avi', '1100011053.avi', '1100011054.avi', '1100011055.avi',
 '1100011056.avi', '1100011057.avi', '1100011058.avi', '1100011059.avi',
 '1100011060.avi', '1100011062.avi', '1100011063.avi', '1100011064.avi',
 '1100011066.avi', '1100011067.avi', '1100011068.avi', '1100011069.avi',
 '1100011070.avi', '1100011071.avi', '1100011072.avi', '1100011073.avi',
 '1100011075.avi', '1100011076.avi', '1100011078.avi', '1100011079.avi',
 '1100011080.avi', '1100011081.avi', '1100011082.avi', '1100011083.avi',
 '1100012001.avi', '1100012003.avi', '1100012007.avi', '1100012008.avi',
 '1100012009.avi', '1100012010.avi', '1100012011.avi', '1100012013.avi',
 '1100012014.avi', '1100012015.avi', '1100012016.avi', '1100012017.avi',
 '1100012018.avi', '1100012021.avi', '1100012022.avi', '1100012023.avi',
 '1100012025.avi', '1100012026.avi', '1100012027.avi', '1100012028.avi',
 '1100012030.avi', '1100012031.avi', '1100012032.avi', '1100012033.avi',
 '1100012036.avi', '1100012037.avi', '1100012038.avi', '1100012041.avi',
 '1100012042.avi', '1100012045.avi', '1100012046.avi', '1100012047.avi',
 '1100012049.avi', '1100012050.avi', '1100012051.avi', '1100012052.avi',
 '1100012057.avi', '1100012059.avi', '1100012060.avi', '1100012061.avi',
 '1100012062.avi', '1100012063.avi', '1100012064.avi', '1100012065.avi',
 '1100012066.avi', '1100012069.avi', '1100021001.avi', '1100021003.avi',
 '1100021015.avi', '1100021038.avi', '1100021039.avi', '1100021040.avi',
 '1100021045.avi', '1100021050.avi', '1100021055.avi', '1100022001.avi',
 '1100022002.avi', '1100022003.avi', '1100022004.avi', '1100022005.avi',
 '1100022008.avi', '1100022009.avi', '1100022014.avi', '1100022019.avi',
 '1100022020.avi', '1100022021.avi', '1100022022.avi', '1100022026.avi',
 '1100022027.avi', '1100022028.avi', '1100022029.avi', '1100022031.avi',
 '1100022035.avi', '1100022038.avi', '1100022039.avi', '1100022045.avi',
 '1100022046.avi', '1100022047.avi', '1100022048.avi', '1100022049.avi',
 '1100022051.avi', '1100022052.avi', '1100022053.avi', '1100022054.avi',
 '1100022055.avi', '1100022056.avi', '1100022057.avi', '1100041006.avi',

]

    
    # Validation files (document 3 - first few as example)  
    validate_files = [
        '4000221001.avi', '4000221002.avi', '4000221006.avi', '4000221008.avi',
        '4000221009.avi', '4000221010.avi', '4000221011.avi', '4000221013.avi'
        # Add more files from document 3 as needed
    ]
    
    # Test files (document 4 - first few as example)
    test_files = [
        '5000441001.avi', '5000441002.avi', '5000441003.avi', '5000441005.avi',
        '5000441006.avi', '5000441007.avi', '5000441008.avi', '5000441009.avi'
        # Add more files from document 4 as needed
    ]
    
    return train_files, validate_files, test_files

def enhanced_feature_engineering(df):
    """Enhanced feature engineering for emotion data with NaN handling"""
    
    print("=== Enhanced Feature Engineering ===")
    
    # Original features
    features_base = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
    
    # Check for missing values in base features
    print("Missing values in base features:")
    for feature in features_base:
        missing_count = df[feature].isna().sum()
        print(f"  {feature}: {missing_count} missing values")
    
    # Fill missing values with median for base features
    for feature in features_base:
        if df[feature].isna().sum() > 0:
            median_val = df[feature].median()
            df[feature].fillna(median_val, inplace=True)
            print(f"  Filled {feature} missing values with median: {median_val}")
    
    # Create interaction features with safe operations
    df['Confusion_Frust'] = df['Confusion'] + df['Frustration']
    df['Boredom_Confusion'] = df['Boredom'] * df['Confusion']
    df['Low_Engagement_High_Confusion'] = ((df['Engagement'] <= 1) & (df['Confusion'] >= 1)).astype(int)
    df['Emotional_Intensity'] = df['Boredom'] + df['Confusion'] + df['Frustration']
    df['Engagement_Ratio'] = df['Engagement'] / (df['Emotional_Intensity'] + 1)  # +1 to avoid division by zero
    
    # Polynomial features for non-linear relationships
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    poly_features = poly.fit_transform(df[features_base])
    poly_feature_names = poly.get_feature_names_out(features_base)
    
    # Add polynomial features to dataframe
    for i, name in enumerate(poly_feature_names):
        if name not in features_base:  # Don't duplicate original features
            df[f'poly_{name}'] = poly_features[:, i]
    
    # Statistical features with NaN handling
    df['Emotion_Variance'] = df[features_base].var(axis=1)
    df['Emotion_Skewness'] = df[features_base].apply(lambda x: stats.skew(x) if len(x.dropna()) > 1 else 0, axis=1)
    df['Emotion_Mean'] = df[features_base].mean(axis=1)
    df['Emotion_Max'] = df[features_base].max(axis=1)
    df['Emotion_Min'] = df[features_base].min(axis=1)
    
    # Handle any remaining NaN values in derived features
    derived_features = ['Emotion_Variance', 'Emotion_Skewness', 'Emotion_Mean', 'Emotion_Max', 'Emotion_Min']
    for feature in derived_features:
        if df[feature].isna().sum() > 0:
            df[feature].fillna(0, inplace=True)  # Fill with 0 for derived features
    
    # Define enhanced feature set
    features_enhanced = [col for col in df.columns if col not in ['ClipID', 'Anxiety'] and not col.startswith('poly_')]
    features_enhanced.extend([col for col in df.columns if col.startswith('poly_')])
    
    # Target variable definition
    # Anxiety = 1 if either Confusion > 0 OR Frustration > 0
    df['Anxiety'] = ((df['Confusion'] > 0) | (df['Frustration'] > 0)).astype(int)
    
    print(f"Total features created: {len(features_enhanced)}")
    print(f"Feature categories:")
    print(f"  - Base features: {len(features_base)}")
    print(f"  - Interaction features: 5")
    print(f"  - Polynomial features: {len([col for col in df.columns if col.startswith('poly_')])}")
    print(f"  - Statistical features: 5")
    
    # Final check for NaN values
    nan_count = df[features_enhanced].isna().sum().sum()
    print(f"Remaining NaN values in features: {nan_count}")
    
    return df, features_enhanced, poly

def train_validate_test_split(df, train_files, validate_files, test_files):
    """Split data according to predefined file lists"""
    
    print("=== Data Splitting ===")
    
    # Create splits based on file lists
    train_df = df[df['ClipID'].isin(train_files)].copy()
    validate_df = df[df['ClipID'].isin(validate_files)].copy()
    test_df = df[df['ClipID'].isin(test_files)].copy()
    
    print(f"Training set: {len(train_df)} samples")
    print(f"Validation set: {len(validate_df)} samples") 
    print(f"Test set: {len(test_df)} samples")
    print(f"Total: {len(train_df) + len(validate_df) + len(test_df)} samples")
    
    # Check class distributions
    print(f"\nClass distributions:")
    train_dist = train_df['Anxiety'].value_counts().to_dict()
    val_dist = validate_df['Anxiety'].value_counts().to_dict()
    test_dist = test_df['Anxiety'].value_counts().to_dict()
    
    print(f"Train - Anxiety: {train_dist}")
    print(f"Validate - Anxiety: {val_dist}")
    print(f"Test - Anxiety: {test_dist}")
    
    # Check if we have both classes in each split
    if len(train_dist) < 2:
        print("WARNING: Training set contains only one class!")
    if len(val_dist) < 2:
        print("WARNING: Validation set contains only one class!")
    if len(test_dist) < 2:
        print("WARNING: Test set contains only one class!")
    
    return train_df, validate_df, test_df

def train_models(X_train, y_train, X_val, y_val):
    """Train and optimize multiple models with robust error handling"""
    
    print("\n=== Model Training and Optimization ===")
    
    # Check class distribution
    unique_classes = np.unique(y_train)
    print(f"Unique classes in training: {unique_classes}")
    
    if len(unique_classes) < 2:
        print("ERROR: Training set contains only one class. Cannot train classifiers.")
        return {}
    
    # Use fewer CV folds for small datasets and ensure stratification works
    min_class_count = min(np.bincount(y_train))
    n_splits = min(3, min_class_count)  # Ensure each fold has at least one sample of each class
    
    if n_splits < 2:
        print(f"WARNING: Not enough samples for cross-validation. Using simple train-validation split.")
        cv = None  # Will use simple fit without CV
    else:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Handle class imbalance
    class_weights = compute_class_weight('balanced', classes=unique_classes, y=y_train)
    class_weight_dict = dict(zip(unique_classes, class_weights))
    print(f"Class weights: {class_weight_dict}")
    
    models = {}
    
    # 1. Random Forest with reduced complexity for smaller datasets
    print("Training Random Forest...")
    try:
        rf_param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [None, 5, 10],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        rf = RandomForestClassifier(random_state=42, class_weight='balanced')
        
        if cv is not None:
            rf_grid = GridSearchCV(rf, rf_param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
            rf_grid.fit(X_train, y_train)
            models['Random Forest'] = rf_grid.best_estimator_
            print(f"Random Forest Best Score: {rf_grid.best_score_:.4f}")
        else:
            # Simple training without CV
            rf.fit(X_train, y_train)
            models['Random Forest'] = rf
            val_score = rf.score(X_val, y_val)
            print(f"Random Forest Validation Score: {val_score:.4f}")
            
    except Exception as e:
        print(f"Random Forest training failed: {e}")
    
    # 2. Histogram-based Gradient Boosting (handles NaN better)
    print("Training Histogram Gradient Boosting...")
    try:
        hgb_param_grid = {
            'learning_rate': [0.1, 0.2],
            'max_iter': [50, 100],
            'max_depth': [3, 5],
        }
        
        hgb = HistGradientBoostingClassifier(random_state=42, class_weight='balanced')
        
        if cv is not None:
            hgb_grid = GridSearchCV(hgb, hgb_param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
            hgb_grid.fit(X_train, y_train)
            models['Hist Gradient Boosting'] = hgb_grid.best_estimator_
            print(f"Hist Gradient Boosting Best Score: {hgb_grid.best_score_:.4f}")
        else:
            hgb.fit(X_train, y_train)
            models['Hist Gradient Boosting'] = hgb
            val_score = hgb.score(X_val, y_val)
            print(f"Hist Gradient Boosting Validation Score: {val_score:.4f}")
            
    except Exception as e:
        print(f"Histogram Gradient Boosting training failed: {e}")
    
    # 3. Logistic Regression
    print("Training Logistic Regression...")
    try:
        lr_param_grid = {
            'C': [0.1, 1, 10],
            'penalty': ['l2'],  # Simplified to avoid solver issues
            'solver': ['liblinear']
        }
        
        lr = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
        
        if cv is not None:
            lr_grid = GridSearchCV(lr, lr_param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
            lr_grid.fit(X_train, y_train)
            models['Logistic Regression'] = lr_grid.best_estimator_
            print(f"Logistic Regression Best Score: {lr_grid.best_score_:.4f}")
        else:
            lr.fit(X_train, y_train)
            models['Logistic Regression'] = lr
            val_score = lr.score(X_val, y_val)
            print(f"Logistic Regression Validation Score: {val_score:.4f}")
            
    except Exception as e:
        print(f"Logistic Regression training failed: {e}")
    
    # 4. Ensemble Model (only if we have multiple models)
    if len(models) >= 2:
        print("Training Ensemble Model...")
        try:
            estimators = [(name.lower().replace(' ', '_'), model) for name, model in models.items()]
            ensemble = VotingClassifier(estimators=estimators, voting='soft')
            ensemble.fit(X_train, y_train)
            models['Ensemble'] = ensemble
        except Exception as e:
            print(f"Ensemble training failed: {e}")
    
    return models

def evaluate_models(models, X_val, y_val, X_test, y_test, feature_names):
    """Evaluate all models on validation and test sets"""
    
    print("\n=== Model Evaluation ===")
    
    if not models:
        print("No models to evaluate!")
        return {}, None, ""
    
    results = {}
    best_model = None
    best_score = 0
    best_model_name = ""
    
    for name, model in models.items():
        print(f"\n{name} Results:")
        
        try:
            # Validation performance
            y_val_pred = model.predict(X_val)
            val_accuracy = accuracy_score(y_val, y_val_pred)
            
            try:
                y_val_pred_proba = model.predict_proba(X_val)[:, 1]
                val_roc_auc = roc_auc_score(y_val, y_val_pred_proba)
            except:
                y_val_pred_proba = None
                val_roc_auc = 'N/A'
            
            print(f"  Validation Accuracy: {val_accuracy:.4f}")
            print(f"  Validation ROC-AUC: {val_roc_auc}")
            
            # Test performance
            y_test_pred = model.predict(X_test)
            test_accuracy = accuracy_score(y_test, y_test_pred)
            
            try:
                y_test_pred_proba = model.predict_proba(X_test)[:, 1]
                test_roc_auc = roc_auc_score(y_test, y_test_pred_proba)
            except:
                y_test_pred_proba = None
                test_roc_auc = 'N/A'
            
            print(f"  Test Accuracy: {test_accuracy:.4f}")
            print(f"  Test ROC-AUC: {test_roc_auc}")
            
            print("  Test Classification Report:")
            print(classification_report(y_test, y_test_pred, indent=4))
            
            # Store results
            results[name] = {
                'val_accuracy': val_accuracy,
                'val_roc_auc': val_roc_auc,
                'test_accuracy': test_accuracy,
                'test_roc_auc': test_roc_auc,
                'y_test_pred': y_test_pred,
                'y_test_pred_proba': y_test_pred_proba
            }
            
            # Track best model based on validation accuracy
            if val_accuracy > best_score:
                best_score = val_accuracy
                best_model = model
                best_model_name = name
                
        except Exception as e:
            print(f"  Evaluation failed: {e}")
    
    if best_model_name:
        print(f"\nBest Model: {best_model_name} with Validation Accuracy: {best_score:.4f}")
    
    return results, best_model, best_model_name

def create_visualizations(results, best_model_name, X_test, y_test, feature_names):
    """Create comprehensive visualizations"""
    
    if not results or not best_model_name:
        print("No results to visualize!")
        return
    
    print(f"\n=== Creating Visualizations for {best_model_name} ===")
    
    best_results = results[best_model_name]
    y_pred = best_results['y_test_pred']
    y_pred_proba = best_results['y_test_pred_proba']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
    axes[0,0].set_title('Confusion Matrix')
    axes[0,0].set_xlabel('Predicted')
    axes[0,0].set_ylabel('Actual')
    
    # 2. Feature Importance (for tree-based models)
    try:
        if hasattr(results[best_model_name], 'feature_importances_'):
            importances = results[best_model_name].feature_importances_
        elif best_model_name == 'Ensemble':
            # Try to get feature importance from first tree-based model in ensemble
            for name, estimator in results[best_model_name].named_estimators_.items():
                if hasattr(estimator, 'feature_importances_'):
                    importances = estimator.feature_importances_
                    break
            else:
                importances = None
        else:
            importances = None
        
        if importances is not None:
            indices = np.argsort(importances)[::-1][:15]  # Top 15 features
            
            axes[0,1].bar(range(len(indices)), importances[indices])
            axes[0,1].set_title('Top 15 Feature Importances')
            axes[0,1].set_xlabel('Features')
            axes[0,1].set_ylabel('Importance')
            axes[0,1].set_xticks(range(len(indices)))
            axes[0,1].set_xticklabels([feature_names[i] for i in indices], rotation=45, ha='right')
        else:
            axes[0,1].text(0.5, 0.5, 'Feature importance\nnot available', ha='center', va='center')
            axes[0,1].set_title('Feature Importance')
    except Exception as e:
        axes[0,1].text(0.5, 0.5, f'Feature importance\nerror: {str(e)}', ha='center', va='center')
        axes[0,1].set_title('Feature Importance')
    
    # 3. ROC Curve
    if y_pred_proba is not None:
        try:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc_score = roc_auc_score(y_test, y_pred_proba)
            
            axes[1,0].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
            axes[1,0].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
            axes[1,0].set_xlabel('False Positive Rate')
            axes[1,0].set_ylabel('True Positive Rate')
            axes[1,0].set_title('ROC Curve')
            axes[1,0].legend()
        except Exception as e:
            axes[1,0].text(0.5, 0.5, f'ROC Curve error:\n{str(e)}', ha='center', va='center')
            axes[1,0].set_title('ROC Curve')
    else:
        axes[1,0].text(0.5, 0.5, 'ROC Curve\nnot available', ha='center', va='center')
        axes[1,0].set_title('ROC Curve')
    
    # 4. Prediction Distribution
    if y_pred_proba is not None:
        try:
            axes[1,1].hist(y_pred_proba[y_test==0], alpha=0.5, label='No Anxiety', bins=10)
            axes[1,1].hist(y_pred_proba[y_test==1], alpha=0.5, label='Anxiety', bins=10)
            axes[1,1].set_xlabel('Predicted Probability')
            axes[1,1].set_ylabel('Frequency')
            axes[1,1].set_title('Prediction Distribution')
            axes[1,1].legend()
        except Exception as e:
            axes[1,1].text(0.5, 0.5, f'Prediction Distribution\nerror: {str(e)}', ha='center', va='center')
            axes[1,1].set_title('Prediction Distribution')
    else:
        axes[1,1].text(0.5, 0.5, 'Prediction Distribution\nnot available', ha='center', va='center')
        axes[1,1].set_title('Prediction Distribution')
    
    plt.tight_layout()
    plt.show()

def save_models_and_artifacts(best_model, scaler, feature_names, poly, best_model_name):
    """Save trained models and preprocessing artifacts"""
    
    print("\n=== Saving Models and Artifacts ===")
    
    if best_model is None:
        print("No model to save!")
        return
    
    # Save best model
    model_filename = f'anxiety_{best_model_name.lower().replace(" ", "_")}_model.joblib'
    joblib.dump(best_model, model_filename)
    print(f"Best model saved as: {model_filename}")
    
    # Save preprocessing artifacts
    joblib.dump(scaler, 'feature_scaler.joblib')
    joblib.dump(feature_names, 'feature_names.joblib') 
    joblib.dump(poly, 'polynomial_features.joblib')
    
    print("Preprocessing artifacts saved:")
    print("  - feature_scaler.joblib")
    print("  - feature_names.joblib")
    print("  - polynomial_features.joblib")

def create_prediction_function(best_model, scaler, feature_names, poly):
    """Create a function for making predictions on new data"""
    
    if best_model is None:
        return None
    
    def predict_anxiety(new_data_dict):
        """
        Predict anxiety for new data
        new_data_dict should contain: Boredom, Engagement, Confusion, Frustration
        """
        try:
            # Create DataFrame from input
            new_df = pd.DataFrame([new_data_dict])
            
            # Apply same feature engineering
            features_base = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
            
            # Interaction features
            new_df['Confusion_Frust'] = new_df['Confusion'] + new_df['Frustration']
            new_df['Boredom_Confusion'] = new_df['Boredom'] * new_df['Confusion']
            new_df['Low_Engagement_High_Confusion'] = ((new_df['Engagement'] <= 1) & (new_df['Confusion'] >= 1)).astype(int)
            new_df['Emotional_Intensity'] = new_df['Boredom'] + new_df['Confusion'] + new_df['Frustration']
            new_df['Engagement_Ratio'] = new_df['Engagement'] / (new_df['Emotional_Intensity'] + 1)
            
            # Polynomial features
            poly_features_new = poly.transform(new_df[features_base])
            poly_feature_names = poly.get_feature_names_out(features_base)
            for i, name in enumerate(poly_feature_names):
                if name not in features_base:
                    new_df[f'poly_{name}'] = poly_features_new[:, i]
            
            # Statistical features
            new_df['Emotion_Variance'] = new_df[features_base].var(axis=1)
            new_df['Emotion_Skewness'] = new_df[features_base].apply(lambda x: stats.skew(x) if len(x.dropna()) > 1 else 0, axis=1)
            new_df['Emotion_Mean'] = new_df[features_base].mean(axis=1)
            new_df['Emotion_Max'] = new_df[features_base].max(axis=1)
            new_df['Emotion_Min'] = new_df[features_base].min(axis=1)
            
            # Handle any NaN values
            for col in new_df.columns:
                if new_df[col].isna().any():
                    new_df[col].fillna(0, inplace=True)
            
            # Select features and scale
            new_X = scaler.transform(new_df[feature_names])
            
            # Predict
            prediction = best_model.predict(new_X)[0]
            
            try:
                probability = best_model.predict_proba(new_X)[0]
                prob_anxiety = probability[1]
                confidence = 'High' if max(probability) > 0.8 else 'Medium' if max(probability) > 0.6 else 'Low'
            except:
                prob_anxiety = None
                confidence = 'N/A'
            
            return {
                'prediction': int(prediction),
                'probability': float(prob_anxiety) if prob_anxiety is not None else None,
                'confidence': confidence
            }
            
        except Exception as e:
            return {
                'prediction': None,
                'probability': None,
                'confidence': 'Error',
                'error': str(e)
            }
    
    return predict_anxiety

def main():
    """Main execution function"""
    
    print("=== Anxiety Prediction Model Training ===")
    
    try:
        # Step 1: Load file lists and data
        train_files, validate_files, test_files = load_file_lists()
        
        # Replace 'your_data_file.csv' with the path to your actual data file
        data_file_path = 'your_data_file.csv'  # Update this path
        df = load_data_from_files(data_file_path, train_files, validate_files, test_files)
        
        # Step 2: Feature engineering
        df, feature_names, poly = enhanced_feature_engineering(df)
        
        # Step 3: Split data according to predefined lists
        train_df, validate_df, test_df = train_validate_test_split(df, train_files, validate_files, test_files)
        
        # Step 4: Prepare features and targets
        X_train = train_df[feature_names]
        y_train = train_df['Anxiety']
        X_val = validate_df[feature_names] 
        y_val = validate_df['Anxiety']
        X_test = test_df[feature_names]
        y_test = test_df['Anxiety']
        
        # Step 5: Feature scaling with imputation
        # Create pipeline with imputer and scaler
        scaler = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"\nDataset Summary:")
        print(f"Features: {len(feature_names)}")
        print(f"Training samples: {len(X_train_scaled)}")
        print(f"Validation samples: {len(X_val_scaled)}")
        print(f"Test samples: {len(X_test_scaled)}")
        
        # Step 6: Train models
        models = train_models(X_train_scaled, y_train, X_val_scaled, y_val)
        
        if not models:
            print("No models were successfully trained!")
            return
        
        # Step 7: Evaluate models
        results, best_model, best_model_name = evaluate_models(models, X_val_scaled, y_val, X_test_scaled, y_test, feature_names)
        
        # Step 8: Create visualizations
        if results and best_model_name:
            create_visualizations(results, best_model_name, X_test_scaled, y_test, feature_names)
        
        # Step 9: Save models and artifacts
        if best_model is not None:
            save_models_and_artifacts(best_model, scaler, feature_names, poly, best_model_name)
        
        # Step 10: Create prediction function
        predict_anxiety = create_prediction_function(best_model, scaler, feature_names, poly)
        
        # Example prediction
        if predict_anxiety is not None:
            example_prediction = predict_anxiety({
                'Boredom': 1,
                'Engagement': 1, 
                'Confusion': 2,
                'Frustration': 1
            })
            
            print(f"\n=== Example Prediction ===")
            print(f"Input: Boredom=1, Engagement=1, Confusion=2, Frustration=1")
            print(f"Prediction: {example_prediction}")
        
        print(f"\n=== Training Complete ===")
        if best_model_name and results:
            print(f"Best Model: {best_model_name}")
            print(f"Final Test Accuracy: {results[best_model_name]['test_accuracy']:.4f}")
            if results[best_model_name]['test_roc_auc'] != 'N/A':
                print(f"Final Test ROC-AUC: {results[best_model_name]['test_roc_auc']:.4f}")
        else:
            print("Training completed with issues - check logs above for details")
    
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()