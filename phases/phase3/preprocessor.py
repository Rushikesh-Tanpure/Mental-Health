"""
Phase 3: Data Preprocessing and Feature Extraction
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler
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

class FeatureExtractor:
    """Extract features from cleaned text data for ML models"""
    
    def __init__(self):
        self.config = config.processing
        self.vectorizer = None
        self.scaler = None
        
        # Depression-related keywords for feature extraction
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
    
    def extract_text_features(self, texts: List[str]) -> Dict[str, Any]:
        """Extract text-based features using TF-IDF"""
        logger.info("🔍 Extracting TF-IDF features...")
        
        # Initialize TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=self.config.max_features,
            ngram_range=self.config.ngram_range,
            stop_words='english',
            lowercase=True,
            strip_accents='ascii'
        )
        
        # Fit and transform texts
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        feature_names = self.vectorizer.get_feature_names_out()
        
        return {
            'tfidf_matrix': tfidf_matrix,
            'feature_names': feature_names.tolist(),
            'vocabulary_size': len(feature_names)
        }
    
    def extract_linguistic_features(self, text: str) -> Dict[str, float]:
        """Extract linguistic and psychological features"""
        
        # Basic text statistics
        word_count = len(text.split())
        char_count = len(text)
        sentence_count = len(re.split(r'[.!?]+', text))
        
        # Depression indicator features
        depression_count = sum(1 for keyword in self.depression_keywords if keyword in text.lower())
        positive_count = sum(1 for keyword in self.positive_keywords if keyword in text.lower())
        
        # Emotional indicators
        negative_words = ['not', 'no', 'never', 'nothing', 'nobody', 'nowhere', 'none']
        negative_count = sum(1 for word in negative_words if word in text.lower())
        
        # First person pronouns (self-focus indicator)
        first_person = ['i', 'me', 'my', 'myself', 'mine']
        first_person_count = sum(1 for word in first_person if word in text.lower().split())
        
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
            'sentiment_score': positive_ratio - depression_ratio  # Simple sentiment
        }
    
    def process_cleaned_tweets(self, limit: int = 1000) -> Dict[str, Any]:
        """Process cleaned tweets and extract features"""
        logger.info("📊 Starting feature extraction process...")
        
        # Get cleaned tweets from database
        cleaned_tweets = tweet_model.get_cleaned_tweets(limit=limit)
        
        if not cleaned_tweets:
            return {
                'status': 'failed',
                'message': 'No cleaned tweets found for processing',
                'processed_count': 0
            }
        
        # Prepare data
        texts = []
        linguistic_features = []
        tweet_ids = []
        
        for tweet in cleaned_tweets:
            text = tweet.get('cleaned_text', '')
            if text:
                texts.append(text)
                tweet_ids.append(str(tweet['_id']))
                
                # Extract linguistic features
                ling_features = self.extract_linguistic_features(text)
                linguistic_features.append(ling_features)
        
        if not texts:
            return {
                'status': 'failed',
                'message': 'No valid texts found for processing',
                'processed_count': 0
            }
        
        # Extract TF-IDF features
        text_features = self.extract_text_features(texts)
        
        # Combine features
        processed_data = []
        for i, tweet_id in enumerate(tweet_ids):
            # Get TF-IDF vector for this tweet
            tfidf_vector = text_features['tfidf_matrix'][i].toarray().flatten()
            
            # Combine with linguistic features
            combined_features = {
                'tfidf_features': tfidf_vector.tolist(),
                'linguistic_features': linguistic_features[i],
                'feature_names': text_features['feature_names']
            }
            
            # Save to database (extend the database model for this)
            processed_doc = {
                'cleaned_tweet_id': tweet_id,
                'features': combined_features,
                'feature_vector_size': len(tfidf_vector),
                'processing_timestamp': datetime.utcnow(),
                'phase': 'processed'
            }
            
            processed_data.append(processed_doc)
        
        # Save processed data
        try:
            # This would save to processed_tweets collection
            for doc in processed_data:
                tweet_model.processed_collection.insert_one(doc)
            
            logger.info(f"✅ Feature extraction completed for {len(processed_data)} tweets")
            
            return {
                'status': 'completed',
                'message': f'Successfully processed {len(processed_data)} tweets',
                'processed_count': len(processed_data),
                'feature_dimensions': {
                    'tfidf_features': len(text_features['feature_names']),
                    'linguistic_features': len(linguistic_features[0]) if linguistic_features else 0
                },
                'ready_for_training': True
            }
            
        except Exception as e:
            logger.error(f"❌ Error saving processed data: {e}")
            return {
                'status': 'failed',
                'message': f'Error saving processed data: {str(e)}',
                'processed_count': 0
            }

class PreprocessingManager:
    """Manager for coordinating preprocessing operations"""
    
    def __init__(self):
        self.extractor = FeatureExtractor()
        self.processing_status = {
            'status': 'idle',
            'last_processing': None,
            'total_processed': 0
        }
    
    def start_preprocessing(self, batch_size: int = 1000) -> Dict[str, Any]:
        """Start preprocessing cleaned tweets"""
        logger.info("🚀 Starting preprocessing phase")
        
        self.processing_status['status'] = 'running'
        self.processing_status['last_processing'] = datetime.utcnow()
        
        try:
            # Process tweets
            results = self.extractor.process_cleaned_tweets(limit=batch_size)
            
            # Update status
            if results['status'] == 'completed':
                self.processing_status['status'] = 'completed'
                self.processing_status['total_processed'] = results['processed_count']
            else:
                self.processing_status['status'] = 'failed'
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Preprocessing failed: {e}")
            self.processing_status['status'] = 'failed'
            return {
                'status': 'failed',
                'message': f'Preprocessing failed: {str(e)}',
                'error': str(e)
            }
    
    def get_preprocessing_status(self) -> Dict[str, Any]:
        """Get current preprocessing status"""
        # Get actual counts from database
        tweet_counts = tweet_model.count_tweets_by_phase()
        
        return {
            'status': self.processing_status['status'],
            'processed_tweets': tweet_counts.get('processed', 0),
            'cleaned_tweets_available': tweet_counts['cleaned'],
            'last_processing': self.processing_status['last_processing'],
            'ready_for_training': tweet_counts.get('processed', 0) > 0,
            'processing_progress': (tweet_counts.get('processed', 0) / max(tweet_counts['cleaned'], 1)) * 100
        }

# Global preprocessing manager instance
preprocessing_manager = PreprocessingManager()
