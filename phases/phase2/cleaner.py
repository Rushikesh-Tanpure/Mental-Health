"""
Phase 2: Data Cleaning and Validation
"""

import re
import string
from typing import List, Dict, Any, Optional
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

class TextCleaner:
    """Text cleaning and validation for social media data"""
    
    def __init__(self):
        self.config = config.processing
        
        # Compile regex patterns for efficiency
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#\w+')
        self.emoji_pattern = re.compile(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF\U00002702-\U000027B0\U000024C2-\U0001F251]+')
        self.extra_spaces_pattern = re.compile(r'\s+')
    
    def clean_text(self, text: str) -> Dict[str, Any]:
        """Clean text and return cleaning results"""
        if not text or not isinstance(text, str):
            return {
                'original_text': text,
                'cleaned_text': '',
                'is_valid': False,
                'cleaning_steps': [],
                'validation_issues': ['Empty or invalid text']
            }
        
        original_text = text
        cleaned_text = text
        cleaning_steps = []
        
        # Remove URLs
        if self.config.remove_urls:
            cleaned_text = self.url_pattern.sub('', cleaned_text)
            cleaning_steps.append('removed_urls')
        
        # Remove mentions
        if self.config.remove_mentions:
            cleaned_text = self.mention_pattern.sub('', cleaned_text)
            cleaning_steps.append('removed_mentions')
        
        # Remove hashtags (optional)
        if self.config.remove_hashtags:
            cleaned_text = self.hashtag_pattern.sub('', cleaned_text)
            cleaning_steps.append('removed_hashtags')
        
        # Remove emojis (optional)
        if self.config.remove_emojis:
            cleaned_text = self.emoji_pattern.sub('', cleaned_text)
            cleaning_steps.append('removed_emojis')
        
        # Remove extra whitespace
        cleaned_text = self.extra_spaces_pattern.sub(' ', cleaned_text)
        cleaned_text = cleaned_text.strip()
        cleaning_steps.append('normalized_whitespace')
        
        # Remove punctuation (optional)
        cleaned_text = cleaned_text.translate(str.maketrans('', '', string.punctuation))
        cleaning_steps.append('removed_punctuation')
        
        # Convert to lowercase
        cleaned_text = cleaned_text.lower()
        cleaning_steps.append('lowercased')
        
        # Validate cleaned text
        validation_result = self._validate_text(cleaned_text, original_text)
        
        return {
            'original_text': original_text,
            'cleaned_text': cleaned_text,
            'is_valid': validation_result['is_valid'],
            'cleaning_steps': cleaning_steps,
            'validation_issues': validation_result['issues'],
            'text_length': len(cleaned_text),
            'original_length': len(original_text)
        }
    
    def _validate_text(self, cleaned_text: str, original_text: str) -> Dict[str, Any]:
        """Validate cleaned text meets quality criteria"""
        issues = []
        
        # Check minimum length
        if len(cleaned_text) < self.config.min_text_length:
            issues.append(f'Text too short (min: {self.config.min_text_length})')
        
        # Check maximum length
        if len(cleaned_text) > self.config.max_text_length:
            issues.append(f'Text too long (max: {self.config.max_text_length})')
        
        # Check if text is not empty after cleaning
        if not cleaned_text.strip():
            issues.append('Text empty after cleaning')
        
        # Check if text has meaningful content (not just numbers/symbols)
        if cleaned_text and re.match(r'^[\d\s\W]*$', cleaned_text):
            issues.append('No meaningful text content')
        
        return {
            'is_valid': len(issues) == 0,
            'issues': issues
        }
    
    def clean_batch(self, tweets: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Clean a batch of tweets"""
        results = {
            'total_processed': 0,
            'valid_tweets': 0,
            'invalid_tweets': 0,
            'cleaning_results': []
        }
        
        for tweet in tweets:
            text = tweet.get('text', '')
            tweet_id = tweet.get('_id') or tweet.get('tweet_id')
            
            # Clean text
            cleaning_result = self.clean_text(text)
            
            # Add tweet metadata
            cleaning_result['original_tweet_id'] = str(tweet_id)
            cleaning_result['tweet_metadata'] = {
                'created_at': tweet.get('created_at'),
                'author_id': tweet.get('author_id'),
                'keywords_matched': tweet.get('keywords_matched', [])
            }
            
            results['cleaning_results'].append(cleaning_result)
            results['total_processed'] += 1
            
            if cleaning_result['is_valid']:
                results['valid_tweets'] += 1
                
                # Save to database
                try:
                    tweet_model.save_cleaned_tweet(str(tweet_id), cleaning_result)
                except Exception as e:
                    logger.error(f"Error saving cleaned tweet {tweet_id}: {e}")
            else:
                results['invalid_tweets'] += 1
        
        return results

class CleaningManager:
    """Manager for coordinating data cleaning operations"""
    
    def __init__(self):
        self.cleaner = TextCleaner()
        self.cleaning_status = {
            'status': 'idle',
            'last_cleaning': None,
            'total_cleaned': 0
        }
    
    def start_cleaning(self, batch_size: int = 100) -> Dict[str, Any]:
        """Start cleaning raw tweets"""
        logger.info("🧹 Starting data cleaning process")
        
        self.cleaning_status['status'] = 'running'
        self.cleaning_status['last_cleaning'] = datetime.utcnow()
        
        try:
            # Get raw tweets that need cleaning
            raw_tweets = tweet_model.get_raw_tweets(limit=batch_size)
            
            if not raw_tweets:
                return {
                    'status': 'completed',
                    'message': 'No raw tweets found to clean',
                    'cleaned_count': 0
                }
            
            # Clean the batch
            cleaning_results = self.cleaner.clean_batch(raw_tweets)
            
            # Update status
            self.cleaning_status['status'] = 'completed'
            self.cleaning_status['total_cleaned'] = cleaning_results['valid_tweets']
            
            logger.info(f"✅ Cleaning completed: {cleaning_results['valid_tweets']} valid tweets")
            
            return {
                'status': 'completed',
                'message': 'Data cleaning completed successfully',
                'results': cleaning_results,
                'next_phase_ready': cleaning_results['valid_tweets'] > 0
            }
            
        except Exception as e:
            logger.error(f"❌ Cleaning failed: {e}")
            self.cleaning_status['status'] = 'failed'
            return {
                'status': 'failed',
                'message': f'Cleaning failed: {str(e)}',
                'error': str(e)
            }
    
    def get_cleaning_status(self) -> Dict[str, Any]:
        """Get current cleaning status"""
        # Get actual counts from database
        tweet_counts = tweet_model.count_tweets_by_phase()
        
        return {
            'status': self.cleaning_status['status'],
            'cleaned_tweets': tweet_counts['cleaned'],
            'raw_tweets_available': tweet_counts['raw'],
            'last_cleaning': self.cleaning_status['last_cleaning'],
            'ready_for_next_phase': tweet_counts['cleaned'] > 0,
            'cleaning_progress': (tweet_counts['cleaned'] / max(tweet_counts['raw'], 1)) * 100
        }

# Global cleaning manager instance
cleaning_manager = CleaningManager()
