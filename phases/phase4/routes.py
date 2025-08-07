"""
Phase 4 API Routes: Model Training Endpoints
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from .trainer import training_manager
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config

# Create router for Phase 4
router = APIRouter(prefix="/api/v1/phase4", tags=["Phase 4: Model Training"])

# Request Models
class TrainingRequest(BaseModel):
    models_to_train: Optional[List[str]] = Field(
        None, 
        description="List of models to train",
        example=["logistic_regression", "random_forest"]
    )
    use_grid_search: bool = Field(True, description="Use grid search for hyperparameter optimization")

@router.get("/status")
async def get_training_status():
    """Get current model training status"""
    try:
        status = training_manager.get_training_status()
        return {
            "phase": "Phase 4: Model Training",
            "status": status,
            "config": {
                "available_models": config.ml.models_to_train,
                "test_size": config.ml.test_size,
                "cross_validation_folds": config.ml.cross_validation_folds,
                "random_state": config.ml.random_state
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting status: {str(e)}")

@router.post("/start-training")
async def start_training(
    background_tasks: BackgroundTasks,
    request: TrainingRequest = TrainingRequest()
):
    """Start model training process"""
    try:
        # Validate model names
        available_models = config.ml.models_to_train
        if request.models_to_train:
            invalid_models = [m for m in request.models_to_train if m not in available_models]
            if invalid_models:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid models: {invalid_models}. Available: {available_models}"
                )
        
        # Start training in background
        def run_training():
            return training_manager.start_training(models_to_train=request.models_to_train)
        
        background_tasks.add_task(run_training)
        
        models_to_train = request.models_to_train or config.ml.models_to_train
        
        return {
            "success": True,
            "message": "Model training started",
            "details": {
                "models_to_train": models_to_train,
                "grid_search": request.use_grid_search,
                "estimated_time": f"{len(models_to_train) * 5}-{len(models_to_train) * 15} minutes",
                "status": "Training started in background"
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@router.get("/models/summary")
async def get_models_summary():
    """Get summary of trained models"""
    try:
        from shared.database import tweet_model
        
        # Get trained models from database
        db_collection = tweet_model.db.get_collection('trained_models')
        models = list(db_collection.find({'is_active': True}))
        
        if not models:
            return {
                "models_summary": {
                    "total_models": 0,
                    "best_model": None,
                    "models": []
                },
                "training_status": "No models trained yet"
            }
        
        # Process models data
        models_info = []
        best_model = None
        best_f1 = 0
        
        for model in models:
            metrics = model.get('performance_metrics', {})
            f1_score = metrics.get('f1_score', 0)
            
            model_info = {
                "name": model.get('model_name'),
                "f1_score": f1_score,
                "accuracy": metrics.get('accuracy', 0),
                "training_date": model.get('training_timestamp'),
                "feature_count": model.get('feature_count', 0)
            }
            
            models_info.append(model_info)
            
            if f1_score > best_f1:
                best_f1 = f1_score
                best_model = model_info
        
        return {
            "models_summary": {
                "total_models": len(models),
                "best_model": best_model,
                "models": models_info
            },
            "training_status": "Models available for prediction"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting summary: {str(e)}")

@router.get("/models/{model_name}/details")
async def get_model_details(model_name: str):
    """Get detailed information about a specific model"""
    try:
        from shared.database import tweet_model
        
        # Get model from database
        db_collection = tweet_model.db.get_collection('trained_models')
        model = db_collection.find_one({'model_name': model_name, 'is_active': True})
        
        if not model:
            raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
        
        # Remove MongoDB ObjectId for JSON serialization
        model.pop('_id', None)
        
        return {
            "model_details": model,
            "performance_analysis": {
                "f1_score": model.get('performance_metrics', {}).get('f1_score', 0),
                "accuracy": model.get('performance_metrics', {}).get('accuracy', 0),
                "cross_validation": {
                    "mean_f1": model.get('performance_metrics', {}).get('cv_mean_f1', 0),
                    "std_f1": model.get('performance_metrics', {}).get('cv_std_f1', 0)
                }
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model details: {str(e)}")

@router.delete("/models/clear")
async def clear_trained_models():
    """Clear all trained models (for testing)"""
    try:
        from shared.database import tweet_model
        
        # Clear models collection
        db_collection = tweet_model.db.get_collection('trained_models')
        result = db_collection.delete_many({})
        
        return {
            "success": True,
            "message": f"Cleared {result.deleted_count} trained models",
            "warning": "This action cannot be undone"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing models: {str(e)}")

@router.get("/test")
async def test_phase4():
    """Test Phase 4 functionality"""
    return {
        "phase": "Phase 4: Model Training",
        "status": "✅ Available",
        "models": [
            "Logistic Regression",
            "Random Forest",
            "Naive Bayes",
            "Support Vector Machine"
        ],
        "features": [
            "Hyperparameter optimization",
            "Cross-validation",
            "Performance metrics",
            "Model comparison"
        ],
        "endpoints": [
            "/api/v1/phase4/status",
            "/api/v1/phase4/start-training",
            "/api/v1/phase4/models/summary",
            "/api/v1/phase4/models/{model_name}/details",
            "/api/v1/phase4/test"
        ]
    }
