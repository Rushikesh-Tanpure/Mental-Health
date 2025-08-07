"""
Phase 4: Machine Learning Model Training
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config
from shared.database import tweet_model

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Train machine learning models for depression detection"""
    
    def __init__(self):
        self.config = config.ml
        self.models = {}
        self.scalers = {}
        self.training_data = None
        self.feature_names = None
        
        # Initialize models with default parameters
        self.model_configs = {
            'logistic_regression': {
                'model': LogisticRegression(random_state=self.config.random_state),
                'params': {
                    'C': [0.1, 1, 10],
                    'solver': ['liblinear', 'lbfgs']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=self.config.random_state),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
                }
            },
            'naive_bayes': {
                'model': MultinomialNB(),
                'params': {
                    'alpha': [0.1, 0.5, 1.0]
                }
            },
            'svm': {
                'model': SVC(random_state=self.config.random_state, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['linear', 'rbf']
                }
            }
        }
    
    def prepare_training_data(self) -> Dict[str, Any]:
        """Prepare training data from processed tweets"""
        logger.info("📊 Preparing training data...")
        
        # Get processed tweets
        processed_tweets = list(tweet_model.processed_collection.find())
        
        if not processed_tweets:
            return {
                'status': 'failed',
                'message': 'No processed tweets found for training',
                'data_prepared': False
            }
        
        # Extract features and labels
        X_features = []
        y_labels = []
        linguistic_features = []
        
        for tweet in processed_tweets:
            features = tweet.get('features', {})
            
            # Get TF-IDF features
            tfidf_features = features.get('tfidf_features', [])
            
            # Get linguistic features
            ling_features = features.get('linguistic_features', {})
            ling_vector = [
                ling_features.get('word_count', 0),
                ling_features.get('char_count', 0),
                ling_features.get('sentence_count', 0),
                ling_features.get('avg_word_length', 0),
                ling_features.get('avg_sentence_length', 0),
                ling_features.get('depression_keyword_count', 0),
                ling_features.get('positive_keyword_count', 0),
                ling_features.get('negative_word_count', 0),
                ling_features.get('first_person_count', 0),
                ling_features.get('depression_ratio', 0),
                ling_features.get('positive_ratio', 0),
                ling_features.get('negative_ratio', 0),
                ling_features.get('first_person_ratio', 0),
                ling_features.get('sentiment_score', 0)
            ]
            
            # Combine features
            if tfidf_features and ling_vector:
                combined_features = tfidf_features + ling_vector
                X_features.append(combined_features)
                
                # Create label based on depression indicators (simple heuristic)
                depression_ratio = ling_features.get('depression_ratio', 0)
                positive_ratio = ling_features.get('positive_ratio', 0)
                
                # Label as depression if depression ratio > positive ratio
                label = 1 if depression_ratio > positive_ratio else 0
                y_labels.append(label)
        
        if not X_features:
            return {
                'status': 'failed',
                'message': 'No valid feature vectors found',
                'data_prepared': False
            }
        
        # Convert to numpy arrays
        X = np.array(X_features)
        y = np.array(y_labels)
        
        # Store training data
        self.training_data = {
            'X': X,
            'y': y,
            'feature_count': X.shape[1],
            'sample_count': X.shape[0],
            'depression_samples': np.sum(y),
            'normal_samples': len(y) - np.sum(y)
        }
        
        logger.info(f"✅ Training data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        
        return {
            'status': 'completed',
            'message': f'Training data prepared successfully',
            'data_prepared': True,
            'stats': self.training_data
        }
    
    def train_model(self, model_name: str, use_grid_search: bool = True) -> Dict[str, Any]:
        """Train a specific model"""
        logger.info(f"🤖 Training {model_name} model...")
        
        if self.training_data is None:
            return {
                'status': 'failed',
                'message': 'Training data not prepared'
            }
        
        if model_name not in self.model_configs:
            return {
                'status': 'failed',
                'message': f'Unknown model: {model_name}'
            }
        
        X = self.training_data['X']
        y = self.training_data['y']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y
        )
        
        # Scale features for some models
        if model_name in ['logistic_regression', 'svm']:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers[model_name] = scaler
        else:
            X_train_scaled = X_train
            X_test_scaled = X_test
        
        # Get model configuration
        model_config = self.model_configs[model_name]
        
        # Train with or without grid search
        if use_grid_search and len(model_config['params']) > 0:
            logger.info(f"🔍 Performing grid search for {model_name}...")
            
            grid_search = GridSearchCV(
                model_config['model'],
                model_config['params'],
                cv=self.config.cross_validation_folds,
                scoring='f1',
                n_jobs=-1
            )
            
            grid_search.fit(X_train_scaled, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
        else:
            best_model = model_config['model']
            best_model.fit(X_train_scaled, y_train)
            best_params = {}
        
        # Make predictions
        y_pred = best_model.predict(X_test_scaled)
        y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1] if hasattr(best_model, 'predict_proba') else None
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Cross-validation score
        cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=self.config.cross_validation_folds, scoring='f1')
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # Store model
        self.models[model_name] = best_model
        
        # Prepare results
        model_results = {
            'model_name': model_name,
            'status': 'completed',
            'metrics': {
                'accuracy': float(accuracy),
                'f1_score': float(f1),
                'cv_mean_f1': float(cv_scores.mean()),
                'cv_std_f1': float(cv_scores.std()),
                'classification_report': class_report
            },
            'best_parameters': best_params,
            'training_info': {
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'feature_count': X.shape[1],
                'cross_validation_folds': self.config.cross_validation_folds
            }
        }
        
        # Save model metadata to database
        self._save_model_metadata(model_name, model_results)
        
        logger.info(f"✅ {model_name} training completed - F1: {f1:.3f}, Accuracy: {accuracy:.3f}")
        
        return model_results
    
    def train_all_models(self) -> Dict[str, Any]:
        """Train all configured models"""
        logger.info("🚀 Training all models...")
        
        # Prepare data first
        data_prep_result = self.prepare_training_data()
        if data_prep_result['status'] != 'completed':
            return data_prep_result
        
        # Train each model
        training_results = {
            'overall_status': 'completed',
            'models_trained': [],
            'best_model': None,
            'training_summary': {}
        }
        
        best_f1 = 0
        best_model_name = None
        
        for model_name in self.config.models_to_train:
            try:
                result = self.train_model(model_name)
                
                if result['status'] == 'completed':
                    training_results['models_trained'].append(model_name)
                    training_results['training_summary'][model_name] = result['metrics']
                    
                    # Track best model
                    model_f1 = result['metrics']['f1_score']
                    if model_f1 > best_f1:
                        best_f1 = model_f1
                        best_model_name = model_name
                
            except Exception as e:
                logger.error(f"❌ Error training {model_name}: {e}")
                training_results['training_summary'][model_name] = {
                    'status': 'failed',
                    'error': str(e)
                }
        
        training_results['best_model'] = {
            'name': best_model_name,
            'f1_score': best_f1
        }
        
        logger.info(f"✅ Training completed! Best model: {best_model_name} (F1: {best_f1:.3f})")
        
        return training_results
    
    def _save_model_metadata(self, model_name: str, results: Dict[str, Any]):
        """Save model metadata to database"""
        try:
            model_doc = {
                'model_name': model_name,
                'model_type': 'depression_detection',
                'training_timestamp': datetime.utcnow(),
                'performance_metrics': results['metrics'],
                'hyperparameters': results['best_parameters'],
                'training_data_count': results['training_info']['train_samples'] + results['training_info']['test_samples'],
                'feature_count': results['training_info']['feature_count'],
                'model_version': '1.0',
                'is_active': True,
                'phase': 'trained'
            }
            
            # This would save to models collection (extend database model)
            # For now, we'll save to a models collection
            db_collection = tweet_model.db.get_collection('trained_models')
            db_collection.insert_one(model_doc)
            
        except Exception as e:
            logger.error(f"Error saving model metadata: {e}")

class TrainingManager:
    """Manager for coordinating model training operations"""
    
    def __init__(self):
        self.trainer = ModelTrainer()
        self.training_status = {
            'status': 'idle',
            'last_training': None,
            'models_trained': []
        }
    
    def start_training(self, models_to_train: Optional[List[str]] = None) -> Dict[str, Any]:
        """Start model training process"""
        logger.info("🚀 Starting model training phase")
        
        self.training_status['status'] = 'running'
        self.training_status['last_training'] = datetime.utcnow()
        
        try:
            # Use specified models or default
            if models_to_train:
                self.trainer.config.models_to_train = models_to_train
            
            # Train models
            results = self.trainer.train_all_models()
            
            # Update status
            if results['overall_status'] == 'completed':
                self.training_status['status'] = 'completed'
                self.training_status['models_trained'] = results['models_trained']
            else:
                self.training_status['status'] = 'failed'
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Training failed: {e}")
            self.training_status['status'] = 'failed'
            return {
                'overall_status': 'failed',
                'message': f'Training failed: {str(e)}',
                'error': str(e)
            }
    
    def get_training_status(self) -> Dict[str, Any]:
        """Get current training status"""
        # Get model count from database
        try:
            db_collection = tweet_model.db.get_collection('trained_models')
            model_count = db_collection.count_documents({'is_active': True})
        except:
            model_count = 0
        
        return {
            'status': self.training_status['status'],
            'models_trained': len(self.training_status['models_trained']),
            'available_models': self.training_status['models_trained'],
            'last_training': self.training_status['last_training'],
            'ready_for_prediction': model_count > 0
        }

# Global training manager instance
training_manager = TrainingManager()
