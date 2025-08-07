"""
Phase 1 API Routes: Data Collection Endpoints
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import asyncio
from .collector import collection_manager
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config

# Create router for Phase 1
router = APIRouter(prefix="/api/v1/phase1", tags=["Phase 1: Data Collection"])

# Request/Response Models
class CollectionRequest(BaseModel):
    target_count: int = Field(1000, description="Total number of tweets to collect", ge=100, le=10000)
    balance_ratio: float = Field(0.5, description="Ratio of depression vs positive tweets", ge=0.1, le=0.9)

@router.get("/status")
async def get_collection_status():
    """Get current data collection status"""
    try:
        status = collection_manager.get_collection_status()
        return {
            "phase": "Phase 1: Data Collection",
            "status": status,
            "config": {
                "api_configured": bool(config.twitter.api_key),
                "database_connected": True
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting status: {str(e)}")

@router.post("/collect/depression-dataset")
async def collect_depression_dataset(
    background_tasks: BackgroundTasks,
    request: CollectionRequest = CollectionRequest()
):
    """Start collecting depression detection dataset"""
    try:
        # Calculate counts based on ratio
        depression_count = int(request.target_count * request.balance_ratio)
        positive_count = request.target_count - depression_count
        
        # Start collection in background
        def run_collection():
            return collection_manager.start_collection(
                depression_count=depression_count,
                positive_count=positive_count
            )
        
        background_tasks.add_task(run_collection)
        
        return {
            "success": True,
            "message": "Depression dataset collection started",
            "details": {
                "target_depression_tweets": depression_count,
                "target_positive_tweets": positive_count,
                "total_target": request.target_count,
                "status": "Collection started in background"
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Collection failed: {str(e)}")

@router.get("/data/summary")
async def get_data_summary():
    """Get summary of collected data"""
    try:
        from shared.database import tweet_model
        
        counts = tweet_model.count_tweets_by_phase()
        
        return {
            "data_summary": {
                "raw_tweets": counts['raw'],
                "cleaned_tweets": counts['cleaned'],
                "processed_tweets": counts.get('processed', 0)
            },
            "collection_health": {
                "ready_for_phase2": counts['raw'] > 0,
                "recommended_minimum": 1000,
                "current_status": "Good" if counts['raw'] >= 100 else "Needs more data"
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting summary: {str(e)}")

@router.delete("/data/clear")
async def clear_collected_data():
    """Clear all collected data (for testing)"""
    try:
        from shared.database import tweet_model
        
        # Clear collections
        tweet_model.raw_collection.delete_many({})
        tweet_model.cleaned_collection.delete_many({})
        
        return {
            "success": True,
            "message": "All collected data cleared",
            "warning": "This action cannot be undone"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing data: {str(e)}")

@router.get("/test")
async def test_phase1():
    """Test Phase 1 functionality"""
    return {
        "phase": "Phase 1: Data Collection",
        "status": "✅ Available",
        "endpoints": [
            "/api/v1/phase1/status",
            "/api/v1/phase1/collect/depression-dataset",
            "/api/v1/phase1/data/summary",
            "/api/v1/phase1/test"
        ]
    }
