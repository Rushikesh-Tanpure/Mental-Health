"""
Shared Configuration for Depression Detection Pipeline
"""

import os
from typing import Dict, Any
from dataclasses import dataclass

@dataclass
class DatabaseConfig:
    """MongoDB Database Configuration"""
    connection_string: str = os.getenv('MONGODB_URL', 'mongodb://localhost:27017/')
    database_name: str = os.getenv('DB_NAME', 'depression_detection')
    
    # Collection names for each phase
    raw_tweets_collection: str = 'raw_tweets'
    cleaned_tweets_collection: str = 'cleaned_tweets'
    processed_tweets_collection: str = 'processed_tweets'
    models_collection: str = 'trained_models'
    predictions_collection: str = 'predictions'

@dataclass
class TwitterAPIConfig:
    """Twitter API Configuration using twitterapi.io"""
    base_url: str = 'https://api.twitterapi.io/v1'
    api_key: str = os.getenv('TWITTERAPI_IO_KEY', '')
    bearer_token: str = os.getenv('TWITTERAPI_IO_BEARER', '')
    
    # Rate limiting
    requests_per_minute: int = 100
    max_tweets_per_request: int = 100

@dataclass
class MLConfig:
    """Machine Learning Configuration"""
    test_size: float = 0.2
    random_state: int = 42
    cross_validation_folds: int = 5
    
    # Model parameters
    models_to_train: list = None
    
    def __post_init__(self):
        if self.models_to_train is None:
            self.models_to_train = [
                'logistic_regression',
                'random_forest',
                'naive_bayes',
                'svm'
            ]

@dataclass
class ProcessingConfig:
    """Data Processing Configuration"""
    min_text_length: int = 10
    max_text_length: int = 280
    
    # Language settings
    language: str = 'english'
    
    # Text cleaning settings
    remove_urls: bool = True
    remove_mentions: bool = True
    remove_hashtags: bool = False  # Keep hashtags for mental health context
    remove_emojis: bool = False    # Keep emojis for sentiment
    
    # Feature extraction
    max_features: int = 5000
    ngram_range: tuple = (1, 2)

# Global configuration instance
class Config:
    def __init__(self):
        self.database = DatabaseConfig()
        self.twitter = TwitterAPIConfig()
        self.ml = MLConfig()
        self.processing = ProcessingConfig()
        
    def validate(self) -> Dict[str, Any]:
        """Validate configuration and return status"""
        issues = []
        
        # Check Twitter API
        if not self.twitter.api_key:
            issues.append("TWITTERAPI_IO_KEY not set")
        
        # Check database connection
        if not self.database.connection_string:
            issues.append("MONGODB_URL not set")
        
        return {
            'valid': len(issues) == 0,
            'issues': issues,
            'config': {
                'database': self.database.database_name,
                'twitter_configured': bool(self.twitter.api_key),
                'models_to_train': self.ml.models_to_train
            }
        }

# Global config instance
config = Config()

# Depression-related keywords for data collection
DEPRESSION_KEYWORDS = [
    "depression", "depressed", "feeling down", "mental health",
    "anxiety", "anxious", "panic attack", "therapy", "counseling",
    "sad", "sadness", "overwhelmed", "hopeless", "stressed",
    "bipolar", "PTSD", "suicidal", "suicide prevention",
    "self harm", "self care", "mindfulness", "emotional support",
    "mental illness", "psychiatric", "antidepressant",
    "counselor", "psychologist", "psychiatrist"
]

# Positive mental health keywords (for balanced dataset)
POSITIVE_MENTAL_HEALTH_KEYWORDS = [
    "mental wellness", "self care", "mindfulness", "meditation",
    "therapy success", "feeling better", "recovery", "healing",
    "support group", "mental health awareness", "resilience",
    "coping strategies", "positive thinking", "gratitude"
]
