"""
Main FastAPI Application - Depression Detection Pipeline
Clean Backend Structure
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
from typing import Dict, Any
import sys
import os

# Add current directory to Python path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import phase routers
from phases.phase1.routes import router as phase1_router
from phases.phase2.routes import router as phase2_router
from phases.phase3.routes import router as phase3_router
from phases.phase4.routes import router as phase4_router
from phases.phase5.routes import router as phase5_router

# Import shared modules
from shared.config import config
from shared.database import db_manager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("🚀 Starting Depression Detection API")
    
    # Validate configuration
    validation = config.validate()
    if not validation['valid']:
        logger.warning(f"⚠️ Configuration issues: {validation['issues']}")
    else:
        logger.info("✅ Configuration validated")
    
    # Test database connection
    if db_manager.connect():
        logger.info("✅ Database connected")
    else:
        logger.error("❌ Database connection failed")
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down API")
    db_manager.close()

# Create FastAPI application
app = FastAPI(
    title="Depression Detection API",
    description="""
    # Depression Detection Pipeline API
    
    A comprehensive machine learning pipeline for depression detection from social media data.
    
    ## Available Phases
    
    - **Phase 1**: Data Collection from Twitter API
    - **Phase 2**: Data Cleaning and Validation
    - **Phase 3**: Data Preprocessing (Coming Soon)
    - **Phase 4**: Model Training (Coming Soon)
    - **Phase 5**: Prediction (Coming Soon)
    
    ## Quick Start
    
    1. Visit `/docs` for interactive API documentation
    2. Check `/health` for system status
    3. Start with `/api/v1/phase1/collect/depression-dataset`
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include phase routers
app.include_router(phase1_router)
app.include_router(phase2_router)
app.include_router(phase3_router)
app.include_router(phase4_router)
app.include_router(phase5_router)

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "name": "Depression Detection API",
        "version": "1.0.0",
        "status": "active",
        "phases": {
            "phase1": {"name": "Data Collection", "status": "✅ Available"},
            "phase2": {"name": "Data Cleaning", "status": "✅ Available"},
            "phase3": {"name": "Data Preprocessing", "status": "✅ Available"},
            "phase4": {"name": "Model Training", "status": "✅ Available"},
            "phase5": {"name": "Depression Prediction", "status": "✅ Available"}
        },
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        db_status = "connected" if db_manager.client else "disconnected"
        config_validation = config.validate()
        
        return {
            "status": "healthy",
            "database": db_status,
            "configuration": config_validation['valid'],
            "phases_ready": ["phase1", "phase2", "phase3", "phase4", "phase5"]
        }
        
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.get("/api/v1/pipeline/status")
async def pipeline_status():
    """Get overall pipeline status"""
    try:
        from phases.phase1.collector import collection_manager
        from phases.phase2.cleaner import cleaning_manager
        from phases.phase3.preprocessor import preprocessing_manager
        from phases.phase4.trainer import training_manager
        from phases.phase5.predictor import prediction_manager
        
        phase1_status = collection_manager.get_collection_status()
        phase2_status = cleaning_manager.get_cleaning_status()
        phase3_status = preprocessing_manager.get_preprocessing_status()
        phase4_status = training_manager.get_training_status()
        phase5_status = prediction_manager.get_prediction_status()
        
        return {
            "phase1": {
                "status": phase1_status.get('status'),
                "tweets_collected": phase1_status.get('raw_tweets_count', 0)
            },
            "phase2": {
                "status": phase2_status.get('status'),
                "tweets_cleaned": phase2_status.get('cleaned_tweets', 0)
            },
            "phase3": {
                "status": phase3_status.get('status'),
                "tweets_processed": phase3_status.get('processed_tweets', 0)
            },
            "phase4": {
                "status": phase4_status.get('status'),
                "models_trained": phase4_status.get('models_trained', 0)
            },
            "phase5": {
                "status": phase5_status.get('status'),
                "predictions_made": phase5_status.get('total_predictions_made', 0)
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
