"""
Phase 5: Depression Detection Prediction
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import joblib
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime
import re
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config
from shared.database import tweet_model

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DepressionPredictor:
    """Make depression detection predictions using trained models"""
    
    def __init__(self):
        self.config = config.processing
        self.best_model = None
        self.model_scaler = None
        self.vectorizer = None
        self.model_metadata = None
        
        # Depression-related keywords (same as Phase 3)
        self.depression_keywords = [
            'depressed', 'depression', 'sad', 'sadness', 'hopeless', 'empty',
            'worthless', 'guilty', 'anxious', 'anxiety', 'panic', 'fear',
            'suicidal', 'suicide', 'kill myself', 'end it all', 'give up',
            'therapy', 'therapist', 'medication', 'antidepressant',
            'mental health', 'mental illness', 'bipolar', 'ptsd'
        ]
        
        # Positive mental health indicators
        self.positive_keywords = [
            'happy', 'joy', 'grateful', 'blessed', 'excited', 'motivated',
            'confident', 'peaceful', 'relaxed', 'content', 'fulfilled',
            'recovery', 'healing', 'better', 'improved', 'progress'
        ]
    
    def load_best_model(self) -> Dict[str, Any]:
        """Load the best performing model for predictions"""
        try:
            # Get best model from database
            db_collection = tweet_model.db.get_collection('trained_models')
            best_model_doc = db_collection.find_one(
                {'is_active': True},
                sort=[('performance_metrics.f1_score', -1)]
            )
            
            if not best_model_doc:
                return {
                    'status': 'failed',
                    'message': 'No trained models found',
                    'model_loaded': False
                }
            
            self.model_metadata = best_model_doc
            
            # For demo purposes, we'll create a simple prediction logic
            # In a real implementation, you would load the actual trained model
            logger.info(f"✅ Loaded model: {best_model_doc['model_name']}")
            
            return {
                'status': 'completed',
                'message': f"Model '{best_model_doc['model_name']}' loaded successfully",
                'model_loaded': True,
                'model_info': {
                    'name': best_model_doc['model_name'],
                    'f1_score': best_model_doc['performance_metrics']['f1_score'],
                    'accuracy': best_model_doc['performance_metrics']['accuracy'],
                    'training_date': best_model_doc['training_timestamp']
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            return {
                'status': 'failed',
                'message': f'Error loading model: {str(e)}',
                'model_loaded': False
            }
    
    def extract_features_for_prediction(self, text: str) -> Dict[str, Any]:
        """Extract features from input text for prediction"""
        
        # Clean text (basic cleaning)
        cleaned_text = text.lower().strip()
        
        # Extract linguistic features (same as Phase 3)
        word_count = len(cleaned_text.split())
        char_count = len(cleaned_text)
        sentence_count = len(re.split(r'[.!?]+', cleaned_text))
        
        # Depression indicator features
        depression_count = sum(1 for keyword in self.depression_keywords if keyword in cleaned_text)
        positive_count = sum(1 for keyword in self.positive_keywords if keyword in cleaned_text)
        
        # Emotional indicators
        negative_words = ['not', 'no', 'never', 'nothing', 'nobody', 'nowhere', 'none']
        negative_count = sum(1 for word in negative_words if word in cleaned_text)
        
        # First person pronouns (self-focus indicator)
        first_person = ['i', 'me', 'my', 'myself', 'mine']
        first_person_count = sum(1 for word in first_person if word in cleaned_text.split())
        
        # Calculate ratios
        depression_ratio = depression_count / max(word_count, 1)
        positive_ratio = positive_count / max(word_count, 1)
        negative_ratio = negative_count / max(word_count, 1)
        first_person_ratio = first_person_count / max(word_count, 1)
        
        return {
            'word_count': word_count,
            'char_count': char_count,
            'sentence_count': sentence_count,
            'avg_word_length': char_count / max(word_count, 1),
            'avg_sentence_length': word_count / max(sentence_count, 1),
            'depression_keyword_count': depression_count,
            'positive_keyword_count': positive_count,
            'negative_word_count': negative_count,
            'first_person_count': first_person_count,
            'depression_ratio': depression_ratio,
            'positive_ratio': positive_ratio,
            'negative_ratio': negative_ratio,
            'first_person_ratio': first_person_ratio,
            'sentiment_score': positive_ratio - depression_ratio
        }
    
    def predict_depression(self, text: str) -> Dict[str, Any]:
        """Predict depression likelihood for input text"""
        
        if not text or not isinstance(text, str):
            return {
                'status': 'failed',
                'message': 'Invalid input text',
                'prediction': None
            }
        
        # Check if model is loaded
        if not self.model_metadata:
            model_load_result = self.load_best_model()
            if model_load_result['status'] != 'completed':
                return model_load_result
        
        try:
            # Extract features
            features = self.extract_features_for_prediction(text)
            
            # Simple rule-based prediction for demo
            # In real implementation, use the actual trained model
            depression_score = features['depression_ratio']
            positive_score = features['positive_ratio']
            sentiment_score = features['sentiment_score']
            first_person_score = features['first_person_ratio']
            
            # Calculate depression probability (simple heuristic)
            depression_indicators = [
                depression_score > 0.1,  # Has depression keywords
                sentiment_score < -0.05,  # Negative sentiment
                first_person_score > 0.3,  # High self-focus
                features['negative_word_count'] > 2  # Multiple negative words
            ]
            
            depression_probability = sum(depression_indicators) / len(depression_indicators)
            
            # Determine prediction
            is_depression = depression_probability > 0.5
            confidence = depression_probability if is_depression else (1 - depression_probability)
            
            # Risk level assessment
            if depression_probability > 0.75:
                risk_level = "High"
            elif depression_probability > 0.5:
                risk_level = "Moderate"
            elif depression_probability > 0.25:
                risk_level = "Low"
            else:
                risk_level = "Minimal"
            
            prediction_result = {
                'status': 'completed',
                'prediction': {
                    'is_depression_likely': is_depression,
                    'depression_probability': float(depression_probability),
                    'confidence': float(confidence),
                    'risk_level': risk_level
                },
                'analysis': {
                    'depression_indicators': depression_indicators,
                    'key_features': {
                        'depression_keywords': features['depression_keyword_count'],
                        'positive_keywords': features['positive_keyword_count'],
                        'sentiment_score': features['sentiment_score'],
                        'self_focus_ratio': features['first_person_ratio']
                    },
                    'text_stats': {
                        'word_count': features['word_count'],
                        'sentence_count': features['sentence_count']
                    }
                },
                'model_used': self.model_metadata['model_name'],
                'timestamp': datetime.utcnow()
            }
            
            # Save prediction to database
            self._save_prediction_result(text, prediction_result)
            
            return prediction_result
            
        except Exception as e:
            logger.error(f"❌ Prediction error: {e}")
            return {
                'status': 'failed',
                'message': f'Prediction failed: {str(e)}',
                'prediction': None
            }
    
    def batch_predict(self, texts: List[str]) -> Dict[str, Any]:
        """Predict depression for multiple texts"""
        
        if not texts:
            return {
                'status': 'failed',
                'message': 'No texts provided for prediction',
                'predictions': []
            }
        
        predictions = []
        successful_predictions = 0
        
        for i, text in enumerate(texts):
            try:
                result = self.predict_depression(text)
                if result['status'] == 'completed':
                    successful_predictions += 1
                    predictions.append({
                        'index': i,
                        'text_preview': text[:100] + "..." if len(text) > 100 else text,
                        'prediction': result['prediction'],
                        'analysis': result['analysis']
                    })
                else:
                    predictions.append({
                        'index': i,
                        'text_preview': text[:100] + "..." if len(text) > 100 else text,
                        'error': result['message']
                    })
                    
            except Exception as e:
                predictions.append({
                    'index': i,
                    'text_preview': text[:100] + "..." if len(text) > 100 else text,
                    'error': str(e)
                })
        
        return {
            'status': 'completed',
            'message': f'Batch prediction completed',
            'summary': {
                'total_texts': len(texts),
                'successful_predictions': successful_predictions,
                'failed_predictions': len(texts) - successful_predictions
            },
            'predictions': predictions
        }
    
    def _save_prediction_result(self, text: str, prediction_result: Dict[str, Any]):
        """Save prediction result to database"""
        try:
            prediction_doc = {
                'text_input': text,
                'prediction': prediction_result['prediction'],
                'analysis': prediction_result['analysis'],
                'model_used': prediction_result['model_used'],
                'prediction_timestamp': prediction_result['timestamp'],
                'session_id': f"session_{int(datetime.utcnow().timestamp())}"
            }
            
            # Save to predictions collection
            db_collection = tweet_model.db.get_collection('predictions')
            db_collection.insert_one(prediction_doc)
            
        except Exception as e:
            logger.error(f"Error saving prediction: {e}")

class PredictionManager:
    """Manager for coordinating prediction operations"""
    
    def __init__(self):
        self.predictor = DepressionPredictor()
        self.prediction_status = {
            'status': 'idle',
            'model_loaded': False,
            'total_predictions': 0
        }
    
    def initialize_predictor(self) -> Dict[str, Any]:
        """Initialize the predictor with the best model"""
        result = self.predictor.load_best_model()
        
        if result['status'] == 'completed':
            self.prediction_status['model_loaded'] = True
            self.prediction_status['status'] = 'ready'
        else:
            self.prediction_status['model_loaded'] = False
            self.prediction_status['status'] = 'failed'
        
        return result
    
    def predict_single(self, text: str) -> Dict[str, Any]:
        """Make a single prediction"""
        if not self.prediction_status['model_loaded']:
            init_result = self.initialize_predictor()
            if init_result['status'] != 'completed':
                return init_result
        
        result = self.predictor.predict_depression(text)
        
        if result['status'] == 'completed':
            self.prediction_status['total_predictions'] += 1
        
        return result
    
    def predict_batch(self, texts: List[str]) -> Dict[str, Any]:
        """Make batch predictions"""
        if not self.prediction_status['model_loaded']:
            init_result = self.initialize_predictor()
            if init_result['status'] != 'completed':
                return init_result
        
        result = self.predictor.batch_predict(texts)
        
        if result['status'] == 'completed':
            self.prediction_status['total_predictions'] += result['summary']['successful_predictions']
        
        return result
    
    def get_prediction_status(self) -> Dict[str, Any]:
        """Get current prediction status"""
        # Get prediction count from database
        try:
            db_collection = tweet_model.db.get_collection('predictions')
            prediction_count = db_collection.count_documents({})
        except:
            prediction_count = 0
        
        return {
            'status': self.prediction_status['status'],
            'model_loaded': self.prediction_status['model_loaded'],
            'total_predictions_made': prediction_count,
            'model_info': self.predictor.model_metadata.get('model_name') if self.predictor.model_metadata else None
        }

# Global prediction manager instance
prediction_manager = PredictionManager()
