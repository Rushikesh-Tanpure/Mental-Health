"""
Phase 3 API Routes: Data Preprocessing Endpoints
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from .preprocessor import preprocessing_manager
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config

# Create router for Phase 3
router = APIRouter(prefix="/api/v1/phase3", tags=["Phase 3: Data Preprocessing"])

# Request Models
class PreprocessingRequest(BaseModel):
    batch_size: int = Field(1000, description="Number of tweets to process", ge=100, le=5000)

@router.get("/status")
async def get_preprocessing_status():
    """Get current preprocessing status"""
    try:
        status = preprocessing_manager.get_preprocessing_status()
        return {
            "phase": "Phase 3: Data Preprocessing",
            "status": status,
            "config": {
                "max_features": config.processing.max_features,
                "ngram_range": config.processing.ngram_range,
                "feature_extraction": "TF-IDF + Linguistic Features"
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting status: {str(e)}")

@router.post("/start-preprocessing")
async def start_preprocessing(
    background_tasks: BackgroundTasks,
    request: PreprocessingRequest = PreprocessingRequest()
):
    """Start preprocessing cleaned tweet data"""
    try:
        # Start preprocessing in background
        def run_preprocessing():
            return preprocessing_manager.start_preprocessing(batch_size=request.batch_size)
        
        background_tasks.add_task(run_preprocessing)
        
        return {
            "success": True,
            "message": "Feature extraction started",
            "details": {
                "batch_size": request.batch_size,
                "features": ["TF-IDF vectors", "Linguistic features", "Depression indicators"],
                "status": "Processing started in background"
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {str(e)}")

@router.get("/features/summary")
async def get_feature_summary():
    """Get summary of extracted features"""
    try:
        from shared.database import tweet_model
        
        counts = tweet_model.count_tweets_by_phase()
        
        return {
            "feature_summary": {
                "processed_tweets": counts.get('processed', 0),
                "cleaned_tweets": counts['cleaned'],
                "processing_rate": (counts.get('processed', 0) / max(counts['cleaned'], 1)) * 100
            },
            "feature_types": {
                "tfidf_features": f"Up to {config.processing.max_features} dimensions",
                "linguistic_features": "14 statistical features",
                "depression_indicators": "Keyword-based sentiment analysis"
            },
            "readiness": {
                "ready_for_training": counts.get('processed', 0) > 0,
                "recommended_minimum": 500,
                "current_status": "Ready" if counts.get('processed', 0) >= 100 else "Need more data"
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting summary: {str(e)}")

@router.get("/features/sample")
async def get_feature_sample():
    """Get a sample of extracted features"""
    try:
        from shared.database import tweet_model
        
        # Get a sample processed tweet
        sample = list(tweet_model.processed_collection.find().limit(1))
        
        if not sample:
            return {
                "message": "No processed tweets found",
                "sample": None
            }
        
        tweet = sample[0]
        features = tweet.get('features', {})
        
        return {
            "sample_features": {
                "linguistic_features": features.get('linguistic_features', {}),
                "tfidf_vector_size": len(features.get('tfidf_features', [])),
                "feature_vector_dimensions": tweet.get('feature_vector_size', 0)
            },
            "processing_info": {
                "processed_at": tweet.get('processing_timestamp'),
                "original_tweet_id": tweet.get('cleaned_tweet_id')
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting sample: {str(e)}")

@router.delete("/data/clear")
async def clear_processed_data():
    """Clear all processed data (for testing)"""
    try:
        from shared.database import tweet_model
        
        # Clear processed collection
        result = tweet_model.processed_collection.delete_many({})
        
        return {
            "success": True,
            "message": f"Cleared {result.deleted_count} processed tweets",
            "warning": "This action cannot be undone"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing data: {str(e)}")

@router.get("/test")
async def test_phase3():
    """Test Phase 3 functionality"""
    return {
        "phase": "Phase 3: Data Preprocessing",
        "status": "✅ Available",
        "features": [
            "TF-IDF feature extraction",
            "Linguistic feature analysis",
            "Depression keyword detection",
            "Statistical text analysis"
        ],
        "endpoints": [
            "/api/v1/phase3/status",
            "/api/v1/phase3/start-preprocessing",
            "/api/v1/phase3/features/summary",
            "/api/v1/phase3/features/sample",
            "/api/v1/phase3/test"
        ]
    }
