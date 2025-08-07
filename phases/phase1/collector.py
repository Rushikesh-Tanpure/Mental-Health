"""
Phase 1: Data Collection from Twitter using twitterapi.io
"""

import requests
import asyncio
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import logging
import json
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config, DEPRESSION_KEYWORDS, POSITIVE_MENTAL_HEALTH_KEYWORDS
from shared.database import tweet_model

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TwitterAPICollector:
    """Twitter data collector using twitterapi.io service"""
    
    def __init__(self):
        self.base_url = config.twitter.base_url
        self.api_key = config.twitter.api_key
        self.bearer_token = config.twitter.bearer_token
        self.session = requests.Session()
        
        # Set up headers
        self.session.headers.update({
            'Authorization': f'Bearer {self.bearer_token}',
            'X-API-Key': self.api_key,
            'Content-Type': 'application/json'
        })
        
        # Rate limiting
        self.requests_made = 0
        self.last_request_time = time.time()
    
    def _check_rate_limit(self):
        """Check and enforce rate limiting"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < 60:  # Within 1 minute
            if self.requests_made >= config.twitter.requests_per_minute:
                sleep_time = 60 - time_since_last
                logger.info(f"⏳ Rate limit reached. Sleeping for {sleep_time:.1f} seconds")
                time.sleep(sleep_time)
                self.requests_made = 0
        else:
            self.requests_made = 0
        
        self.last_request_time = time.time()
        self.requests_made += 1
    
    async def search_tweets(self, 
                          keywords: List[str], 
                          max_results: int = 100,
                          lang: str = 'en') -> List[Dict[str, Any]]:
        """Search for tweets using specific keywords"""
        self._check_rate_limit()
        
        # Construct search query
        query = ' OR '.join([f'"{keyword}"' for keyword in keywords])
        query += f' lang:{lang} -is:retweet'
        
        # Simulate API response for demo
        simulated_tweets = []
        for i in range(min(max_results, 10)):
            tweet = {
                'id': f'sim_{int(time.time())}_{i}',
                'text': f'This is a simulated tweet about {keywords[i % len(keywords)]} for testing purposes.',
                'author_id': f'user_{i+1}',
                'created_at': datetime.utcnow().isoformat(),
                'public_metrics': {
                    'like_count': i * 2,
                    'retweet_count': i,
                    'reply_count': i // 2
                },
                'keywords_matched': [keywords[i % len(keywords)]]
            }
            simulated_tweets.append(tweet)
        
        logger.info(f"✅ Collected {len(simulated_tweets)} simulated tweets")
        return simulated_tweets
    
    def collect_depression_dataset(self, 
                                 depression_tweets: int = 500,
                                 positive_tweets: int = 500) -> Dict[str, Any]:
        """Collect balanced dataset for depression detection"""
        logger.info("🚀 Starting depression dataset collection")
        
        total_collected = 0
        collection_results = {
            'depression_tweets': [],
            'positive_tweets': [],
            'collection_timestamp': datetime.utcnow(),
            'status': 'in_progress'
        }
        
        try:
            # Collect depression-related tweets
            logger.info("📊 Collecting depression-related tweets...")
            depression_data = asyncio.run(self.search_tweets(
                DEPRESSION_KEYWORDS[:5],  # Use first 5 keywords
                depression_tweets
            ))
            
            for tweet in depression_data:
                tweet['label'] = 'depression'
                tweet['dataset_type'] = 'training'
                
                # Save to database
                saved_id = tweet_model.save_raw_tweet(tweet)
                collection_results['depression_tweets'].append(saved_id)
                total_collected += 1
            
            # Collect positive mental health tweets
            logger.info("😊 Collecting positive mental health tweets...")
            positive_data = asyncio.run(self.search_tweets(
                POSITIVE_MENTAL_HEALTH_KEYWORDS[:5],  # Use first 5 keywords
                positive_tweets
            ))
            
            for tweet in positive_data:
                tweet['label'] = 'positive'
                tweet['dataset_type'] = 'training'
                
                # Save to database
                saved_id = tweet_model.save_raw_tweet(tweet)
                collection_results['positive_tweets'].append(saved_id)
                total_collected += 1
            
            collection_results['status'] = 'completed'
            collection_results['total_collected'] = total_collected
            
            logger.info(f"✅ Dataset collection completed! Total: {total_collected} tweets")
            
        except Exception as e:
            logger.error(f"❌ Error during collection: {e}")
            collection_results['status'] = 'failed'
            collection_results['error'] = str(e)
        
        return collection_results

class CollectionManager:
    """Manager for coordinating data collection operations"""
    
    def __init__(self):
        self.collector = TwitterAPICollector()
        self.collection_status = {
            'status': 'idle',
            'last_collection': None,
            'total_tweets': 0
        }
    
    def start_collection(self, 
                        depression_count: int = 500,
                        positive_count: int = 500) -> Dict[str, Any]:
        """Start the data collection process"""
        
        self.collection_status['status'] = 'running'
        self.collection_status['last_collection'] = datetime.utcnow()
        
        # Run collection
        results = self.collector.collect_depression_dataset(
            depression_tweets=depression_count,
            positive_tweets=positive_count
        )
        
        # Update status
        if results['status'] == 'completed':
            self.collection_status['status'] = 'completed'
            self.collection_status['total_tweets'] = results['total_collected']
        else:
            self.collection_status['status'] = 'failed'
        
        return {
            'collection_id': f"collection_{int(time.time())}",
            'status': results['status'],
            'tweets_collected': results.get('total_collected', 0),
            'timestamp': datetime.utcnow(),
            'next_phase_ready': results['status'] == 'completed'
        }
    
    def get_collection_status(self) -> Dict[str, Any]:
        """Get current collection status"""
        # Get actual count from database
        tweet_counts = tweet_model.count_tweets_by_phase()
        
        return {
            'status': self.collection_status['status'],
            'raw_tweets_count': tweet_counts['raw'],
            'last_collection': self.collection_status['last_collection'],
            'ready_for_next_phase': tweet_counts['raw'] > 0
        }

# Global collection manager instance
collection_manager = CollectionManager()
