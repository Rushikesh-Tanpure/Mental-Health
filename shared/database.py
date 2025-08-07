"""
Database Models and Connection Management
"""

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from datetime import datetime
from typing import Dict, Any, List, Optional
import logging
from .config import config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseManager:
    """MongoDB Database Manager for Depression Detection Pipeline"""
    
    def __init__(self):
        self.client: Optional[MongoClient] = None
        self.db: Optional[Database] = None
        self.connect()
    
    def connect(self) -> bool:
        """Connect to MongoDB database"""
        try:
            self.client = MongoClient(config.database.connection_string)
            self.db = self.client[config.database.database_name]
            
            # Test connection
            self.client.admin.command('ping')
            logger.info(f"✅ Connected to MongoDB: {config.database.database_name}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to connect to MongoDB: {e}")
            return False
    
    def get_collection(self, collection_name: str) -> Collection:
        """Get a specific collection"""
        if self.db is None:
            raise Exception("Database not connected")
        return self.db[collection_name]
    
    def close(self):
        """Close database connection"""
        if self.client:
            self.client.close()
            logger.info("📤 Database connection closed")

class TweetDataModel:
    """Data model for tweet storage and retrieval"""
    
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
        self.raw_collection = db_manager.get_collection(config.database.raw_tweets_collection)
        self.cleaned_collection = db_manager.get_collection(config.database.cleaned_tweets_collection)
        self.processed_collection = db_manager.get_collection(config.database.processed_tweets_collection)
    
    def save_raw_tweet(self, tweet_data: Dict[str, Any]) -> str:
        """Save raw tweet data from Twitter API"""
        tweet_document = {
            'tweet_id': tweet_data.get('id'),
            'text': tweet_data.get('text'),
            'author_id': tweet_data.get('author_id'),
            'created_at': tweet_data.get('created_at'),
            'public_metrics': tweet_data.get('public_metrics', {}),
            'keywords_matched': tweet_data.get('keywords_matched', []),
            'collection_timestamp': datetime.utcnow(),
            'phase': 'raw',
            'source': 'twitterapi.io'
        }
        
        result = self.raw_collection.insert_one(tweet_document)
        return str(result.inserted_id)
    
    def save_cleaned_tweet(self, tweet_id: str, cleaned_data: Dict[str, Any]) -> str:
        """Save cleaned tweet data"""
        cleaned_document = {
            'original_tweet_id': tweet_id,
            'cleaned_text': cleaned_data.get('cleaned_text'),
            'original_text': cleaned_data.get('original_text'),
            'cleaning_applied': cleaned_data.get('cleaning_steps', []),
            'text_length': len(cleaned_data.get('cleaned_text', '')),
            'is_valid': cleaned_data.get('is_valid', True),
            'cleaning_timestamp': datetime.utcnow(),
            'phase': 'cleaned'
        }
        
        result = self.cleaned_collection.insert_one(cleaned_document)
        return str(result.inserted_id)
    
    def get_raw_tweets(self, limit: int = 100, skip: int = 0) -> List[Dict]:
        """Get raw tweets for processing"""
        return list(self.raw_collection.find().skip(skip).limit(limit))
    
    def get_cleaned_tweets(self, limit: int = 100, skip: int = 0) -> List[Dict]:
        """Get cleaned tweets for preprocessing"""
        return list(self.cleaned_collection.find({'is_valid': True}).skip(skip).limit(limit))
    
    def count_tweets_by_phase(self) -> Dict[str, int]:
        """Count tweets in each phase"""
        return {
            'raw': self.raw_collection.count_documents({}),
            'cleaned': self.cleaned_collection.count_documents({'is_valid': True}),
            'processed': self.processed_collection.count_documents({})
        }

# Global database manager instance
db_manager = DatabaseManager()
tweet_model = TweetDataModel(db_manager)
