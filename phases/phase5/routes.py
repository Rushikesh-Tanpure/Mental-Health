"""
Phase 5 API Routes: Depression Detection Prediction Endpoints
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from .predictor import prediction_manager
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shared.config import config

# Create router for Phase 5
router = APIRouter(prefix="/api/v1/phase5", tags=["Phase 5: Depression Prediction"])

# Request Models
class PredictionRequest(BaseModel):
    text: str = Field(..., description="Text to analyze for depression indicators", min_length=10)

class BatchPredictionRequest(BaseModel):
    texts: List[str] = Field(..., description="List of texts to analyze", min_items=1, max_items=50)

class PredictionResponse(BaseModel):
    is_depression_likely: bool
    depression_probability: float
    confidence: float
    risk_level: str

@router.get("/status")
async def get_prediction_status():
    """Get current prediction system status"""
    try:
        status = prediction_manager.get_prediction_status()
        return {
            "phase": "Phase 5: Depression Prediction",
            "status": status,
            "capabilities": {
                "single_prediction": True,
                "batch_prediction": True,
                "risk_assessment": True,
                "feature_analysis": True
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting status: {str(e)}")

@router.post("/predict", response_model=Dict[str, Any])
async def predict_depression(request: PredictionRequest):
    """Predict depression likelihood for a single text"""
    try:
        result = prediction_manager.predict_single(request.text)
        
        if result['status'] != 'completed':
            raise HTTPException(status_code=500, detail=result['message'])
        
        return {
            "success": True,
            "input": {
                "text": request.text,
                "text_length": len(request.text)
            },
            "prediction": result['prediction'],
            "analysis": result['analysis'],
            "model_info": {
                "model_used": result['model_used'],
                "timestamp": result['timestamp']
            },
            "recommendations": _generate_recommendations(result['prediction'])
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@router.post("/predict/batch")
async def predict_depression_batch(request: BatchPredictionRequest):
    """Predict depression likelihood for multiple texts"""
    try:
        result = prediction_manager.predict_batch(request.texts)
        
        if result['status'] != 'completed':
            raise HTTPException(status_code=500, detail=result['message'])
        
        return {
            "success": True,
            "batch_info": {
                "total_texts": len(request.texts),
                "processing_summary": result['summary']
            },
            "predictions": result['predictions'],
            "overall_analysis": _analyze_batch_results(result['predictions'])
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@router.get("/models/current")
async def get_current_model():
    """Get information about the currently loaded model"""
    try:
        # Initialize predictor if needed
        if not prediction_manager.prediction_status['model_loaded']:
            init_result = prediction_manager.initialize_predictor()
            if init_result['status'] != 'completed':
                raise HTTPException(status_code=503, detail="No trained models available")
        
        model_info = prediction_manager.predictor.model_metadata
        
        return {
            "current_model": {
                "name": model_info['model_name'],
                "performance": {
                    "f1_score": model_info['performance_metrics']['f1_score'],
                    "accuracy": model_info['performance_metrics']['accuracy']
                },
                "training_date": model_info['training_timestamp'],
                "feature_count": model_info['feature_count']
            },
            "model_capabilities": {
                "depression_detection": True,
                "risk_assessment": True,
                "confidence_scoring": True,
                "feature_analysis": True
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting model info: {str(e)}")

@router.get("/predictions/history")
async def get_prediction_history(limit: int = 10):
    """Get recent prediction history"""
    try:
        from shared.database import tweet_model
        
        # Get recent predictions from database
        db_collection = tweet_model.db.get_collection('predictions')
        predictions = list(
            db_collection.find({})
            .sort('prediction_timestamp', -1)
            .limit(limit)
        )
        
        # Process predictions for response
        processed_predictions = []
        for pred in predictions:
            processed_predictions.append({
                "text_preview": pred['text_input'][:100] + "..." if len(pred['text_input']) > 100 else pred['text_input'],
                "prediction": pred['prediction'],
                "timestamp": pred['prediction_timestamp'],
                "model_used": pred['model_used']
            })
        
        return {
            "recent_predictions": processed_predictions,
            "total_predictions": db_collection.count_documents({}),
            "summary": {
                "depression_detected": sum(1 for p in processed_predictions if p['prediction']['is_depression_likely']),
                "normal_detected": sum(1 for p in processed_predictions if not p['prediction']['is_depression_likely'])
            }
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting history: {str(e)}")

@router.post("/analyze/text")
async def analyze_text_features(text: str):
    """Analyze text features without making a prediction"""
    try:
        if not text or len(text.strip()) < 10:
            raise HTTPException(status_code=400, detail="Text must be at least 10 characters long")
        
        # Extract features using the predictor
        features = prediction_manager.predictor.extract_features_for_prediction(text)
        
        return {
            "text_analysis": {
                "input_text": text,
                "text_length": len(text),
                "features": features
            },
            "insights": {
                "depression_keywords_found": features['depression_keyword_count'],
                "positive_keywords_found": features['positive_keyword_count'],
                "sentiment_indicator": features['sentiment_score'],
                "self_focus_level": "High" if features['first_person_ratio'] > 0.3 else "Normal"
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@router.delete("/predictions/clear")
async def clear_predictions():
    """Clear all prediction history (for testing)"""
    try:
        from shared.database import tweet_model
        
        # Clear predictions collection
        db_collection = tweet_model.db.get_collection('predictions')
        result = db_collection.delete_many({})
        
        return {
            "success": True,
            "message": f"Cleared {result.deleted_count} predictions",
            "warning": "This action cannot be undone"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing predictions: {str(e)}")

@router.get("/test")
async def test_phase5():
    """Test Phase 5 functionality"""
    return {
        "phase": "Phase 5: Depression Prediction",
        "status": "✅ Available",
        "capabilities": [
            "Single text prediction",
            "Batch text prediction",
            "Risk level assessment",
            "Feature analysis",
            "Prediction history"
        ],
        "risk_levels": ["Minimal", "Low", "Moderate", "High"],
        "endpoints": [
            "/api/v1/phase5/status",
            "/api/v1/phase5/predict",
            "/api/v1/phase5/predict/batch",
            "/api/v1/phase5/models/current",
            "/api/v1/phase5/predictions/history",
            "/api/v1/phase5/analyze/text",
            "/api/v1/phase5/test"
        ]
    }

def _generate_recommendations(prediction: Dict[str, Any]) -> List[str]:
    """Generate recommendations based on prediction results"""
    recommendations = []
    
    if prediction['is_depression_likely']:
        if prediction['risk_level'] == 'High':
            recommendations.extend([
                "Consider seeking professional mental health support",
                "Contact a mental health crisis line if needed",
                "Reach out to trusted friends or family members"
            ])
        elif prediction['risk_level'] == 'Moderate':
            recommendations.extend([
                "Consider speaking with a counselor or therapist",
                "Practice self-care and stress management techniques",
                "Monitor mood and seek support if symptoms worsen"
            ])
        else:
            recommendations.extend([
                "Continue monitoring mental health",
                "Maintain healthy lifestyle habits",
                "Consider preventive mental health resources"
            ])
    else:
        recommendations.extend([
            "Continue maintaining good mental health practices",
            "Stay connected with supportive relationships",
            "Be aware of mental health and check in regularly"
        ])
    
    return recommendations

def _analyze_batch_results(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze batch prediction results"""
    if not predictions:
        return {}
    
    total_predictions = len([p for p in predictions if 'prediction' in p])
    depression_detected = len([p for p in predictions if p.get('prediction', {}).get('is_depression_likely', False)])
    
    risk_levels = {}
    for pred in predictions:
        if 'prediction' in pred:
            risk_level = pred['prediction'].get('risk_level', 'Unknown')
            risk_levels[risk_level] = risk_levels.get(risk_level, 0) + 1
    
    return {
        "overall_statistics": {
            "total_analyzed": total_predictions,
            "depression_indicators": depression_detected,
            "normal_indicators": total_predictions - depression_detected,
            "depression_rate": (depression_detected / max(total_predictions, 1)) * 100
        },
        "risk_distribution": risk_levels,
        "recommendations": [
            f"Depression indicators found in {depression_detected}/{total_predictions} texts",
            "Review high-risk cases for potential follow-up",
            "Consider pattern analysis for preventive measures"
        ]
    }
