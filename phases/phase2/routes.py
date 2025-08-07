"""
Phase 2 API Routes: Data Cleaning Endpoints
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from .cleaner import cleaning_manager
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config

# Create router for Phase 2
router = APIRouter(prefix="/api/v1/phase2", tags=["Phase 2: Data Cleaning"])

# Request Models
class CleaningRequest(BaseModel):
    batch_size: int = Field(100, description="Number of tweets to clean in one batch", ge=10, le=1000)

@router.get("/status")
async def get_cleaning_status():
    """Get current data cleaning status"""
    try:
        status = cleaning_manager.get_cleaning_status()
        return {
            "phase": "Phase 2: Data Cleaning",
            "status": status,
            "config": {
                "min_text_length": config.processing.min_text_length,
                "max_text_length": config.processing.max_text_length,
                "language": config.processing.language
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting status: {str(e)}")

@router.post("/start-cleaning")
async def start_cleaning(
    background_tasks: BackgroundTasks,
    request: CleaningRequest = CleaningRequest()
):
    """Start cleaning raw tweet data"""
    try:
        # Start cleaning in background
        def run_cleaning():
            return cleaning_manager.start_cleaning(batch_size=request.batch_size)
        
        background_tasks.add_task(run_cleaning)
        
        return {
            "success": True,
            "message": "Data cleaning started",
            "details": {
                "batch_size": request.batch_size,
                "status": "Cleaning started in background"
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cleaning failed: {str(e)}")

@router.get("/data/summary")
async def get_cleaning_summary():
    """Get summary of cleaned data"""
    try:
        from shared.database import tweet_model
        
        counts = tweet_model.count_tweets_by_phase()
        
        return {
            "cleaning_summary": {
                "raw_tweets": counts['raw'],
                "cleaned_tweets": counts['cleaned'],
                "cleaning_rate": (counts['cleaned'] / max(counts['raw'], 1)) * 100
            },
            "quality_metrics": {
                "ready_for_phase3": counts['cleaned'] > 0,
                "recommended_minimum": 500,
                "current_status": "Good" if counts['cleaned'] >= 100 else "Needs more data"
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting summary: {str(e)}")

@router.post("/clean/sample")
async def clean_sample_text(text: str):
    """Test text cleaning on a sample"""
    try:
        from .cleaner import TextCleaner
        
        cleaner = TextCleaner()
        result = cleaner.clean_text(text)
        
        return {
            "original": result['original_text'],
            "cleaned": result['cleaned_text'],
            "is_valid": result['is_valid'],
            "cleaning_steps": result['cleaning_steps'],
            "issues": result.get('validation_issues', [])
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cleaning text: {str(e)}")

@router.delete("/data/clear")
async def clear_cleaned_data():
    """Clear all cleaned data (for testing)"""
    try:
        from shared.database import tweet_model
        
        # Clear cleaned collection
        tweet_model.cleaned_collection.delete_many({})
        
        return {
            "success": True,
            "message": "All cleaned data cleared",
            "warning": "This action cannot be undone"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing data: {str(e)}")

@router.get("/test")
async def test_phase2():
    """Test Phase 2 functionality"""
    return {
        "phase": "Phase 2: Data Cleaning",
        "status": "✅ Available",
        "endpoints": [
            "/api/v1/phase2/status",
            "/api/v1/phase2/start-cleaning",
            "/api/v1/phase2/data/summary",
            "/api/v1/phase2/clean/sample",
            "/api/v1/phase2/test"
        ]
    }
