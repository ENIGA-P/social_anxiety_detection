import unittest
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from unittest.mock import patch, MagicMock, mock_open, call
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
import joblib

# Assume the class is imported from the main module
# from anxiety_predictor import AnxietyPredictor

class TestAnxietyPredictor(unittest.TestCase):
    """Comprehensive unit tests for AnxietyPredictor class"""
    
    def setUp(self):
        """Set up test fixtures before each test method"""
        self.predictor = AnxietyPredictor(random_state=42)
        
        # Create comprehensive sample test data
        self.sample_data = pd.DataFrame({
            'ClipID': ['clip_001.avi', 'clip_002.avi', 'clip_003.avi', 'clip_004.avi', 'clip_005.avi',
                      'clip_006.avi', 'clip_007.avi', 'clip_008.avi', 'clip_009.avi', 'clip_010.avi'],
            'Boredom': [0, 1, 2, 0, 3, 1, 0, 2, 1, 3],
            'Engagement': [3, 2, 1, 3, 0, 2, 3, 1, 2, 0],
            'Confusion': [0, 2, 1, 0, 2, 1, 0, 3, 2, 1],
            'Frustration': [0, 1, 3, 0, 2, 1, 0, 2, 3, 2]
        })
        
        # Create file lists for testing with proper distribution
        self.train_files = ['clip_001.avi', 'clip_002.avi', 'clip_003.avi', 'clip_004.avi', 'clip_005.avi', 'clip_006.avi']
        self.validate_files = ['clip_007.avi', 'clip_008.avi']
        self.test_files = ['clip_009.avi', 'clip_010.avi']
        
        # Create temporary directory for testing file operations
        self.temp_dir = tempfile.mkdtemp()
        
        # Sample training data with proper class distribution
        np.random.seed(42)
        self.X_train_sample = np.random.randn(100, 10)
        self.y_train_sample = np.random.choice([0, 1], 100, p=[0.6, 0.4])
        self.X_val_sample = np.random.randn(20, 10)
        self.y_val_sample = np.random.choice([0, 1], 20, p=[0.6, 0.4])
    
    def tearDown(self):
        """Clean up after each test method"""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    def test_init(self):
        """Test AnxietyPredictor initialization"""
        predictor = AnxietyPredictor(random_state=123)
        
        self.assertEqual(predictor.random_state, 123)
        self.assertEqual(predictor.models, {})
        self.assertEqual(predictor.results, {})
        self.assertIsNone(predictor.best_model)
        self.assertEqual(predictor.best_model_name, "")
        self.assertIsNone(predictor.scaler)
        self.assertIsNone(predictor.feature_selector)
        self.assertIsNone(predictor.poly)
        self.assertEqual(predictor.feature_names, [])
        self.assertFalse(predictor.is_trained)
    
    def test_load_file_lists(self):
        """Test loading of predefined file lists"""
        train_files, validate_files, test_files = self.predictor.load_file_lists()
        
        # Check that lists are returned and contain expected patterns
        self.assertIsInstance(train_files, list)
        self.assertIsInstance(validate_files, list)
        self.assertIsInstance(test_files, list)
        
        # Check that all files have .avi extension
        for file_list in [train_files, validate_files, test_files]:
            for filename in file_list:
                self.assertTrue(filename.endswith('.avi'))
        
        # Check that train set is largest
        self.assertGreater(len(train_files), len(validate_files))
        self.assertGreater(len(train_files), len(test_files))
        
        # Check for reasonable distribution
        total_files = len(train_files) + len(validate_files) + len(test_files)
        self.assertGreaterEqual(len(train_files) / total_files, 0.6)  # At least 60% for training
    
    @patch('pandas.read_csv')
    def test_load_data_from_files_success(self, mock_read_csv):
        """Test successful data loading from CSV file"""
        mock_read_csv.return_value = self.sample_data.copy()
        
        result_df = self.predictor.load_data_from_files(
            'dummy_path.csv', self.train_files, self.validate_files, self.test_files
        )
        
        mock_read_csv.assert_called_once_with('dummy_path.csv')
        self.assertIsInstance(result_df, pd.DataFrame)
        self.assertEqual(len(result_df), len(self.sample_data))
        
        # Check required columns exist
        expected_cols = ['ClipID', 'Boredom', 'Engagement', 'Confusion', 'Frustration']
        for col in expected_cols:
            self.assertIn(col, result_df.columns)
    
    @patch('pandas.read_csv')
    def test_load_data_from_files_missing_columns(self, mock_read_csv):
        """Test data loading when required columns are missing"""
        incomplete_data = pd.DataFrame({
            'ClipID': ['clip_001.avi'],
            'Boredom': [1],
            'Engagement': [2]
            # Missing Confusion and Frustration
        })
        mock_read_csv.return_value = incomplete_data
        
        with self.assertRaises(ValueError) as context:
            self.predictor.load_data_from_files(
                'dummy_path.csv', self.train_files, self.validate_files, self.test_files
            )
        
        self.assertIn("Missing required columns", str(context.exception))
    
    @patch('pandas.read_csv')
    def test_load_data_from_files_file_not_found(self, mock_read_csv):
        """Test data loading when file doesn't exist"""
        mock_read_csv.side_effect = FileNotFoundError("File not found")
        
        result_df = self.predictor.load_data_from_files(
            'nonexistent.csv', self.train_files, self.validate_files, self.test_files
        )
        
        # Should return synthetic data
        self.assertIsInstance(result_df, pd.DataFrame)
        self.assertIn('ClipID', result_df.columns)
        self.assertEqual(len(result_df), len(self.train_files + self.validate_files + self.test_files))
    
    def test_create_synthetic_data(self):
        """Test synthetic data creation with proper validation"""
        synthetic_df = self.predictor._create_synthetic_data(
            self.train_files, self.validate_files, self.test_files
        )
        
        # Check data structure
        expected_cols = ['ClipID', 'Boredom', 'Engagement', 'Confusion', 'Frustration']
        for col in expected_cols:
            self.assertIn(col, synthetic_df.columns)
        
        # Check data size
        expected_size = len(self.train_files + self.validate_files + self.test_files)
        self.assertEqual(len(synthetic_df), expected_size)
        
        # Check ClipID matches input files
        expected_files = set(self.train_files + self.validate_files + self.test_files)
        self.assertEqual(set(synthetic_df['ClipID']), expected_files)
        
        # Check value ranges (0-3 for emotions)
        for emotion_col in ['Boredom', 'Engagement', 'Confusion', 'Frustration']:
            non_null_values = synthetic_df[emotion_col].dropna()
            if len(non_null_values) > 0:
                self.assertTrue(all(0 <= v <= 3 for v in non_null_values))
        
        # Check for reasonable amount of missing values (should be around 7%)
        missing_percentages = []
        for col in expected_cols[1:]:  # Skip ClipID
            missing_pct = synthetic_df[col].isna().sum() / len(synthetic_df)
            missing_percentages.append(missing_pct)
        
        avg_missing = np.mean(missing_percentages)
        self.assertLess(avg_missing, 0.15)  # Should be less than 15%
    
    def test_enhanced_feature_engineering(self):
        """Test comprehensive feature engineering process"""
        df_copy = self.sample_data.copy()
        
        # Add some missing values to test imputation
        df_copy.loc[0, 'Boredom'] = np.nan
        df_copy.loc[1, 'Confusion'] = np.nan
        
        result_df, feature_cols = self.predictor.enhanced_feature_engineering(df_copy)
        
        # Check that target variable was created
        self.assertIn('Anxiety', result_df.columns)
        
        # Check anxiety target values are binary
        anxiety_values = result_df['Anxiety'].unique()
        self.assertTrue(all(val in [0, 1] for val in anxiety_values))
        
        # Check that new features were created
        expected_derived_features = [
            'Confusion_Frustration_Sum', 'Total_Negative_Emotion',
            'Emotional_Balance', 'Dominant_Emotion_Value',
            'High_Confusion', 'Anxiety_Pattern_1'
        ]
        
        for feature in expected_derived_features:
            self.assertIn(feature, result_df.columns)
        
        # Check that original features are still present
        original_features = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
        for feature in original_features:
            self.assertIn(feature, result_df.columns)
        
        # Check feature_cols excludes non-feature columns
        self.assertNotIn('ClipID', feature_cols)
        self.assertNotIn('Anxiety', feature_cols)
        
        # Check no missing values in engineered features
        for col in feature_cols:
            self.assertEqual(result_df[col].isna().sum(), 0)
        
        # Check polynomial object was stored
        self.assertIsNotNone(self.predictor.poly)
    
    def test_train_validate_test_split(self):
        """Test data splitting functionality"""
        df_with_anxiety = self.sample_data.copy()
        df_with_anxiety['Anxiety'] = np.random.choice([0, 1], len(df_with_anxiety))
        
        train_df, val_df, test_df = self.predictor.train_validate_test_split(
            df_with_anxiety, self.train_files, self.validate_files, self.test_files
        )
        
        # Check split sizes
        self.assertEqual(len(train_df), len(self.train_files))
        self.assertEqual(len(val_df), len(self.validate_files))
        self.assertEqual(len(test_df), len(self.test_files))
        
        # Check that all original data is preserved
        total_split_size = len(train_df) + len(val_df) + len(test_df)
        self.assertEqual(total_split_size, len(df_with_anxiety))
        
        # Check that ClipIDs match expected files
        self.assertEqual(set(train_df['ClipID']), set(self.train_files))
        self.assertEqual(set(val_df['ClipID']), set(self.validate_files))
        self.assertEqual(set(test_df['ClipID']), set(self.test_files))
    
    def test_calculate_metrics(self):
        """Test metrics calculation function"""
        # Create test predictions
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1, 0, 0])
        y_pred_proba = np.array([0.2, 0.7, 0.8, 0.9, 0.1, 0.4])
        
        metrics = self.predictor._calculate_metrics(y_true, y_pred, y_pred_proba)
        
        # Check that all expected metrics are present
        expected_metrics = ['accuracy', 'precision', 'recall', 'f1', 'mcc', 'roc_auc']
        for metric in expected_metrics:
            self.assertIn(metric, metrics)
        
        # Check metric value ranges
        self.assertGreaterEqual(metrics['accuracy'], 0)
        self.assertLessEqual(metrics['accuracy'], 1)
        self.assertGreaterEqual(metrics['f1'], 0)
        self.assertLessEqual(metrics['f1'], 1)
        
        # Test without probabilities
        metrics_no_proba = self.predictor._calculate_metrics(y_true, y_pred)
        self.assertNotIn('roc_auc', metrics_no_proba)
    
    def test_train_models_with_valid_data(self):
        """Test model training with valid data"""
        models = self.predictor.train_models(
            self.X_train_sample, self.y_train_sample, 
            self.X_val_sample, self.y_val_sample
        )
        
        # Check that models were trained
        self.assertGreater(len(models), 0)
        self.assertEqual(models, self.predictor.models)
        
        # Check that expected models are present
        expected_models = ['Random Forest', 'Logistic Regression', 'Naive Bayes']
        for model_name in expected_models:
            self.assertIn(model_name, models)
        
        # Check that models can make predictions
        for model_name, model in models.items():
            predictions = model.predict(self.X_val_sample)
            self.assertEqual(len(predictions), len(self.y_val_sample))
            self.assertTrue(all(pred in [0, 1] for pred in predictions))
    
    def test_train_models_single_class(self):
        """Test model training behavior with single class data"""
        # Create single-class data
        y_single_class = np.zeros(100)
        
        models = self.predictor.train_models(
            self.X_train_sample, y_single_class, 
            self.X_val_sample, np.zeros(20)
        )
        
        # Should return empty dict when only one class present
        self.assertEqual(len(models), 0)
    
    def test_evaluate_models(self):
        """Test model evaluation functionality"""
        # First train some models
        self.predictor.train_models(
            self.X_train_sample, self.y_train_sample,
            self.X_val_sample, self.y_val_sample
        )
        
        # Create test data
        X_test = np.random.randn(15, 10)
        y_test = np.random.choice([0, 1], 15)
        
        results, best_model, best_model_name = self.predictor.evaluate_models(
            self.X_val_sample, self.y_val_sample, X_test, y_test
        )
        
        # Check results structure
        self.assertIsInstance(results, dict)
        self.assertGreater(len(results), 0)
        
        # Check that best model was selected
        self.assertIsNotNone(best_model)
        self.assertIsNotNone(best_model_name)
        self.assertIn(best_model_name, results)
        
        # Check result structure for each model
        for model_name, result in results.items():
            self.assertIn('val_metrics', result)
            self.assertIn('test_metrics', result)
            self.assertIn('y_val_pred', result)
            self.assertIn('y_test_pred', result)
            
            # Check metrics
            for metrics in [result['val_metrics'], result['test_metrics']]:
                self.assertIn('accuracy', metrics)
                self.assertIn('f1', metrics)
    
    def test_evaluate_models_no_models(self):
        """Test evaluation when no models are trained"""
        results, best_model, best_model_name = self.predictor.evaluate_models(
            self.X_val_sample, self.y_val_sample, 
            self.X_val_sample, self.y_val_sample
        )
        
        self.assertEqual(results, {})
        self.assertIsNone(best_model)
        self.assertEqual(best_model_name, "")
    
    def test_feature_selection_rfe(self):
        """Test RFE feature selection"""
        n_features = 20
        X_train = np.random.randn(50, n_features)
        X_val = np.random.randn(10, n_features)
        y_train = np.random.choice([0, 1], 50)
        y_val = np.random.choice([0, 1], 10)
        
        # Set up feature names
        self.predictor.feature_names = [f'feature_{i}' for i in range(n_features)]
        
        X_train_selected, X_val_selected, selected_features = self.predictor.feature_selection(
            X_train, y_train, X_val, y_val, method='rfe', k=10
        )
        
        # Check dimensions
        self.assertEqual(X_train_selected.shape[1], 10)
        self.assertEqual(X_val_selected.shape[1], 10)
        self.assertEqual(len(selected_features), 10)
        
        # Check that feature selector was stored
        self.assertIsNotNone(self.predictor.feature_selector)
    
    def test_feature_selection_univariate(self):
        """Test univariate feature selection"""
        n_features = 15
        X_train = np.random.randn(50, n_features)
        X_val = np.random.randn(10, n_features)
        y_train = np.random.choice([0, 1], 50)
        y_val = np.random.choice([0, 1], 10)
        
        self.predictor.feature_names = [f'feature_{i}' for i in range(n_features)]
        
        X_train_selected, X_val_selected, selected_features = self.predictor.feature_selection(
            X_train, y_train, X_val, y_val, method='univariate', k=8
        )
        
        self.assertEqual(X_train_selected.shape[1], 8)
        self.assertEqual(len(selected_features), 8)
    
    def test_create_prediction_function(self):
        """Test prediction function creation"""
        # Setup a trained predictor
        self.predictor.is_trained = True
        self.predictor.best_model = RandomForestClassifier(random_state=42)
        self.predictor.scaler = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        self.predictor.feature_names = ['Boredom', 'Engagement']  # Simplified for testing
        
        # Fit the scaler with some dummy data
        dummy_data = np.random.randn(10, 2)
        self.predictor.scaler.fit(dummy_data)
        
        # Fit the model with some dummy data
        dummy_y = np.random.choice([0, 1], 10)
        self.predictor.best_model.fit(dummy_data, dummy_y)
        
        predict_fn = self.predictor.create_prediction_function()
        
        self.assertIsNotNone(predict_fn)
        self.assertTrue(callable(predict_fn))
        
        # Test prediction
        test_input = {'Boredom': 1, 'Engagement': 2, 'Confusion': 0, 'Frustration': 1}
        result = predict_fn(test_input)
        
        # Check result structure
        self.assertIn('prediction', result)
        self.assertIn('prediction_label', result)
        self.assertIn('confidence', result)
        
        # Check prediction value
        self.assertIn(result['prediction'], [0, 1])
        self.assertIn(result['prediction_label'], ['Anxiety', 'No Anxiety'])
    
    def test_create_prediction_function_not_trained(self):
        """Test prediction function creation when model not trained"""
        predict_fn = self.predictor.create_prediction_function()
        self.assertIsNone(predict_fn)
    
    def test_predict_single_trained(self):
        """Test single prediction with trained model"""
        # Setup trained predictor
        self.predictor.is_trained = True
        self.predictor.best_model = RandomForestClassifier(random_state=42)
        self.predictor.scaler = Pipeline([
            ('imputer', SimpleImputer()),
            ('scaler', StandardScaler())
        ])
        self.predictor.feature_names = ['test_feature']
        
        # Mock the prediction function
        def mock_predict_fn(data):
            return {'prediction': 1, 'prediction_label': 'Anxiety'}
        
        with patch.object(self.predictor, 'create_prediction_function', return_value=mock_predict_fn):
            result = self.predictor.predict_single(1, 2, 0, 1)
            
            self.assertEqual(result['prediction'], 1)
            self.assertEqual(result['prediction_label'], 'Anxiety')
    
    def test_predict_single_not_trained(self):
        """Test single prediction when model not trained"""
        with self.assertRaises(ValueError) as context:
            self.predictor.predict_single(1, 2, 0, 1)
        
        self.assertIn("Model not trained yet", str(context.exception))
    
    @patch('joblib.dump')
    @patch('os.makedirs')
    def test_save_model_artifacts(self, mock_makedirs, mock_joblib_dump):
        """Test saving model artifacts"""
        # Setup trained predictor
        self.predictor.is_trained = True
        self.predictor.best_model = RandomForestClassifier()
        self.predictor.best_model_name = "Random Forest"
        self.predictor.scaler = StandardScaler()
        self.predictor.feature_names = ['feature1', 'feature2']
        self.predictor.results = {
            'Random Forest': {'test_metrics': {'accuracy': 0.85}}
        }
        
        self.predictor.save_model_artifacts('test_dir')
        
        # Check that directory creation was attempted
        mock_makedirs.assert_called_once_with('test_dir', exist_ok=True)
        
        # Check that joblib.dump was called multiple times
        self.assertGreater(mock_joblib_dump.call_count, 3)
        
        # Check that model, scaler, and metadata were saved
        saved_objects = [call[0][0] for call in mock_joblib_dump.call_args_list]
        self.assertIn(self.predictor.best_model, saved_objects)
        self.assertIn(self.predictor.scaler, saved_objects)
        self.assertIn(self.predictor.feature_names, saved_objects)
    
    def test_save_model_artifacts_not_trained(self):
        """Test saving artifacts when model not trained"""
        with patch('builtins.print') as mock_print:  # Capture logger output indirectly
            self.predictor.save_model_artifacts()
            # The method should exit early without errors
    
    @patch.object(AnxietyPredictor, 'load_data_from_files')
    @patch.object(AnxietyPredictor, 'enhanced_feature_engineering')
    @patch.object(AnxietyPredictor, 'train_validate_test_split')
    @patch.object(AnxietyPredictor, 'train_models')
    @patch.object(AnxietyPredictor, 'evaluate_models')
    @patch.object(AnxietyPredictor, 'create_comprehensive_visualizations')
    def test_fit_integration(self, mock_viz, mock_eval, mock_train, mock_split, mock_fe, mock_load):
        """Test the complete fit pipeline integration"""
        # Mock return values
        mock_load.return_value = self.sample_data
        mock_fe.return_value = (self.sample_data, ['feature1', 'feature2'])
        mock_split.return_value = (
            self.sample_data[:6], self.sample_data[6:8], self.sample_data[8:]
        )
        mock_train.return_value = {'Random Forest': RandomForestClassifier()}
        mock_eval.return_value = ({}, RandomForestClassifier(), 'Random Forest')
        
        # Run fit
        result = self.predictor.fit('dummy_path.csv')
        
        # Check that all methods were called
        mock_load.assert_called_once()
        mock_fe.assert_called_once()
        mock_split.assert_called_once()
        mock_train.assert_called_once()
        mock_eval.assert_called_once()
        
        # Check that predictor state was updated
        self.assertTrue(self.predictor.is_trained)
        self.assertEqual(result, self.predictor)
    
    def test_edge_case_empty_dataframe(self):
        """Test behavior with empty dataframe"""
        empty_df = pd.DataFrame()
        
        with self.assertRaises((ValueError, KeyError)):
            self.predictor.enhanced_feature_engineering(empty_df)
    
    def test_edge_case_single_row(self):
        """Test behavior with single row dataframe"""
        single_row_df = pd.DataFrame({
            'ClipID': ['clip_001.avi'],
            'Boredom': [1],
            'Engagement': [2],
            'Confusion': [0],
            'Frustration': [1]
        })
        
        result_df, feature_cols = self.predictor.enhanced_feature_engineering(single_row_df)
        
        # Should handle single row gracefully
        self.assertEqual(len(result_df), 1)
        self.assertGreater(len(feature_cols), 4)  # Should have derived features
    
    def test_anxiety_target_creation_logic(self):
        """Test the logic for creating anxiety target variable"""
        test_data = pd.DataFrame({
            'ClipID': ['clip_001.avi', 'clip_002.avi', 'clip_003.avi'],
            'Boredom': [0, 1, 2],
            'Engagement': [3, 2, 1],
            'Confusion': [0, 1, 0],  # clip_002 has confusion >= 1
            'Frustration': [0, 0, 2]  # clip_003 has frustration >= 1
        })
        
        result_df, _ = self.predictor.enhanced_feature_engineering(test_data)
        
        # Check anxiety target creation
        expected_anxiety = [0, 1, 1]  # Only clip_001 should be 0 (no confusion or frustration)
        actual_anxiety = result_df['Anxiety'].tolist()
        
        self.assertEqual(actual_anxiety, expected_anxiety)


class TestAnxietyPredictorIntegration(unittest.TestCase):
    """Integration tests for the complete workflow"""
    
    def setUp(self):
        self.predictor = AnxietyPredictor(random_state=42)
        self.temp_dir = tempfile.mkdtemp()
        
        # Create a more comprehensive test dataset
        self.test_data = pd.DataFrame({
            'ClipID': [f'clip_{i:03d}.avi' for i in range(50)],
            'Boredom': np.random.choice([0, 1, 2, 3], 50),
            'Engagement': np.random.choice([0, 1, 2, 3], 50),
            'Confusion': np.random.choice([0, 1, 2, 3], 50),
            'Frustration': np.random.choice([0, 1, 2, 3], 50)
        })
        
        # Save test data to file
        self.test_file_path = os.path.join(self.temp_dir, 'test_data.csv')
        self.test_data.to_csv(self.test_file_path, index=False)
    
    def tearDown(self):
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
    
    @patch('matplotlib.pyplot.show')  # Prevent plots from showing during tests
    def test_full_pipeline_with_real_data(self, mock_show):
        """Test the complete pipeline with actual data processing"""
        # This test uses the actual data file
        result = self.predictor.fit(self.test_file_path, use_feature_selection=True)
        
        # Check that training completed successfully
        self.assertTrue(self.predictor.is_trained)
        self.assertIsNotNone(self.predictor.best_model)
        self.assertGreater(len(self.predictor.models), 0)
        self.assertGreater(len(self.predictor.results), 0)
        
        # Test prediction functionality
        test_prediction = self.predictor.predict_single(1, 2, 0, 1)
        self.assertIn('prediction', test_prediction)
        self.assertIn('prediction_label', test_prediction)


if __name__ == '__main__':
    # Configure test runner
    unittest.TestLoader.sortTestMethodsUsing = None
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTest(loader.loadTestsFromTestCase(TestAnxietyPredictor))
    suite.addTest(loader.loadTestsFromTestCase(TestAnxietyPredictorIntegration))
    
    # Run tests with detailed output
    runner = unittest.TextTestRunner(verbosity=2, stream=None)
    result = runner.run(suite)
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    if result.failures:
        print(f"\nFAILURES:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback.split('AssertionError: ')[-1].split('\\n')[0]}")
    
    if result.errors:
        print(f"\nERRORS:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback.split('\\n')[-2]}")


# Additional utility functions for running specific test categories

def run_unit_tests_only():
    """Run only the basic unit tests"""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestAnxietyPredictor)
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)

def run_integration_tests_only():
    """Run only the integration tests"""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestAnxietyPredictorIntegration)
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)

def run_specific_test(test_class_name, test_method_name):
    """Run a specific test method"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    if test_class_name == "TestAnxietyPredictor":
        test_class = TestAnxietyPredictor
    elif test_class_name == "TestAnxietyPredictorIntegration":
        test_class = TestAnxietyPredictorIntegration
    else:
        print(f"Unknown test class: {test_class_name}")
        return
    
    suite.addTest(test_class(test_method_name))
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite)


# Test data generators for additional testing scenarios

class TestDataGenerator:
    """Utility class to generate test data for various scenarios"""
    
    @staticmethod
    def create_balanced_dataset(n_samples=100, random_state=42):
        """Create a balanced dataset with equal class distribution"""
        np.random.seed(random_state)
        data = {
            'ClipID': [f'clip_{i:04d}.avi' for i in range(n_samples)],
            'Boredom': np.random.choice([0, 1, 2, 3], n_samples),
            'Engagement': np.random.choice([0, 1, 2, 3], n_samples),
            'Confusion': np.random.choice([0, 1, 2, 3], n_samples),
            'Frustration': np.random.choice([0, 1, 2, 3], n_samples)
        }
        return pd.DataFrame(data)
    
    @staticmethod
    def create_imbalanced_dataset(n_samples=100, anxiety_ratio=0.1, random_state=42):
        """Create an imbalanced dataset with specified anxiety ratio"""
        np.random.seed(random_state)
        
        n_anxiety = int(n_samples * anxiety_ratio)
        n_no_anxiety = n_samples - n_anxiety
        
        # Create anxiety cases (higher confusion/frustration)
        anxiety_data = {
            'ClipID': [f'anxiety_{i:04d}.avi' for i in range(n_anxiety)],
            'Boredom': np.random.choice([1, 2, 3], n_anxiety, p=[0.3, 0.4, 0.3]),
            'Engagement': np.random.choice([0, 1, 2], n_anxiety, p=[0.4, 0.4, 0.2]),
            'Confusion': np.random.choice([1, 2, 3], n_anxiety, p=[0.3, 0.4, 0.3]),
            'Frustration': np.random.choice([1, 2, 3], n_anxiety, p=[0.3, 0.4, 0.3])
        }
        
        # Create no-anxiety cases (lower confusion/frustration)
        no_anxiety_data = {
            'ClipID': [f'no_anxiety_{i:04d}.avi' for i in range(n_no_anxiety)],
            'Boredom': np.random.choice([0, 1, 2], n_no_anxiety, p=[0.5, 0.3, 0.2]),
            'Engagement': np.random.choice([1, 2, 3], n_no_anxiety, p=[0.3, 0.4, 0.3]),
            'Confusion': np.random.choice([0, 1], n_no_anxiety, p=[0.7, 0.3]),
            'Frustration': np.random.choice([0, 1], n_no_anxiety, p=[0.7, 0.3])
        }
        
        anxiety_df = pd.DataFrame(anxiety_data)
        no_anxiety_df = pd.DataFrame(no_anxiety_data)
        
        combined_df = pd.concat([anxiety_df, no_anxiety_df], ignore_index=True)
        return combined_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    @staticmethod
    def create_dataset_with_missing_values(n_samples=100, missing_ratio=0.2, random_state=42):
        """Create dataset with specified ratio of missing values"""
        np.random.seed(random_state)
        
        data = TestDataGenerator.create_balanced_dataset(n_samples, random_state)
        
        # Add missing values
        emotion_cols = ['Boredom', 'Engagement', 'Confusion', 'Frustration']
        for col in emotion_cols:
            mask = np.random.random(n_samples) < missing_ratio
            data.loc[mask, col] = np.nan
        
        return data


# Performance testing utilities

class PerformanceTestMixin:
    """Mixin class for performance testing utilities"""
    
    def measure_execution_time(self, func, *args, **kwargs):
        """Measure execution time of a function"""
        import time
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        return result, execution_time
    
    def assert_execution_time_under(self, func, max_seconds, *args, **kwargs):
        """Assert that function executes under specified time"""
        _, execution_time = self.measure_execution_time(func, *args, **kwargs)
        self.assertLess(execution_time, max_seconds, 
                       f"Function took {execution_time:.2f}s, expected under {max_seconds}s")


class TestAnxietyPredictorPerformance(unittest.TestCase, PerformanceTestMixin):
    """Performance tests for AnxietyPredictor"""
    
    def setUp(self):
        self.predictor = AnxietyPredictor(random_state=42)
        self.large_dataset = TestDataGenerator.create_balanced_dataset(1000)
    
    def test_feature_engineering_performance(self):
        """Test that feature engineering completes in reasonable time"""
        self.assert_execution_time_under(
            self.predictor.enhanced_feature_engineering,
            5.0,  # Should complete in under 5 seconds
            self.large_dataset.copy()
        )
    
    def test_model_training_performance(self):
        """Test that model training completes in reasonable time"""
        # Setup data
        df, features = self.predictor.enhanced_feature_engineering(self.large_dataset.copy())
        X = df[features].values
        y = df['Anxiety'].values
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.assert_execution_time_under(
            self.predictor.train_models,
            30.0,  # Should complete in under 30 seconds
            X_train, y_train, X_val, y_val
        )


# Mock data for testing edge cases

class MockDataScenarios:
    """Collection of mock data scenarios for edge case testing"""
    
    @staticmethod
    def get_all_zeros_data():
        """Data where all emotion values are 0"""
        return pd.DataFrame({
            'ClipID': ['clip_001.avi', 'clip_002.avi'],
            'Boredom': [0, 0],
            'Engagement': [0, 0],
            'Confusion': [0, 0],
            'Frustration': [0, 0]
        })
    
    @staticmethod
    def get_all_max_values_data():
        """Data where all emotion values are at maximum"""
        return pd.DataFrame({
            'ClipID': ['clip_001.avi', 'clip_002.avi'],
            'Boredom': [3, 3],
            'Engagement': [3, 3],
            'Confusion': [3, 3],
            'Frustration': [3, 3]
        })
    
    @staticmethod
    def get_all_missing_data():
        """Data where all emotion values are missing"""
        return pd.DataFrame({
            'ClipID': ['clip_001.avi', 'clip_002.avi'],
            'Boredom': [np.nan, np.nan],
            'Engagement': [np.nan, np.nan],
            'Confusion': [np.nan, np.nan],
            'Frustration': [np.nan, np.nan]
        })
    
    @staticmethod
    def get_duplicate_clipid_data():
        """Data with duplicate ClipIDs"""
        return pd.DataFrame({
            'ClipID': ['clip_001.avi', 'clip_001.avi', 'clip_002.avi'],
            'Boredom': [1, 2, 0],
            'Engagement': [2, 1, 3],
            'Confusion': [0, 1, 0],
            'Frustration': [1, 0, 0]
        })


# Additional edge case tests

class TestAnxietyPredictorEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions"""
    
    def setUp(self):
        self.predictor = AnxietyPredictor(random_state=42)
    
    def test_all_zeros_data(self):
        """Test behavior with all zero emotion values"""
        data = MockDataScenarios.get_all_zeros_data()
        result_df, features = self.predictor.enhanced_feature_engineering(data)
        
        # All anxiety values should be 0 (no confusion or frustration)
        self.assertTrue(all(result_df['Anxiety'] == 0))
    
    def test_all_max_values_data(self):
        """Test behavior with all maximum emotion values"""
        data = MockDataScenarios.get_all_max_values_data()
        result_df, features = self.predictor.enhanced_feature_engineering(data)
        
        # All anxiety values should be 1 (high confusion and frustration)
        self.assertTrue(all(result_df['Anxiety'] == 1))
    
    def test_all_missing_data(self):
        """Test behavior with all missing emotion values"""
        data = MockDataScenarios.get_all_missing_data()
        result_df, features = self.predictor.enhanced_feature_engineering(data)
        
        # Should handle missing values through imputation
        for col in ['Boredom', 'Engagement', 'Confusion', 'Frustration']:
            self.assertFalse(result_df[col].isna().any())
    
    def test_duplicate_clipid_handling(self):
        """Test that duplicate ClipIDs are handled appropriately"""
        data = MockDataScenarios.get_duplicate_clipid_data()
        
        # This should not cause errors in feature engineering
        result_df, features = self.predictor.enhanced_feature_engineering(data)
        self.assertEqual(len(result_df), len(data))


if __name__ == '__main__':
    # Example usage of different test runners
    print("Running all tests...")
    
    # Run all tests
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Or run specific categories
    # print("\nRunning only unit tests...")
    # run_unit_tests_only()
    
    # print("\nRunning only integration tests...")
    # run_integration_tests_only()
    
    # Or run a specific test
    # print("\nRunning specific test...")
    # run_specific_test("TestAnxietyPredictor", "test_init")