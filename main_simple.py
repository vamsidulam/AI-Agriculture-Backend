from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import json
import os
from pathlib import Path
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn
import random
import base64
from PIL import Image
import io
import numpy as np

app = FastAPI(
    title="AI Agriculture Soil Analysis API (Simple Version)",
    description="API for soil type classification, crop recommendation, and pesticide suggestion - No ML model required",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load dataset
df = pd.read_csv("data/sample_soil_dataset.csv")
soil_recommendations = {}

# Prepare recommendations
for soil_type in df['soil_type'].unique():
    soil_data = df[df['soil_type'] == soil_type]
    
    # Get unique crops and pesticides
    crops = set()
    pesticides = set()
    
    for _, row in soil_data.iterrows():
        if pd.notna(row['recommended_crops']):
            crops.update([crop.strip() for crop in str(row['recommended_crops']).split(',')])
        if pd.notna(row['recommended_pesticides']):
            pesticides.update([pest.strip() for pest in str(row['recommended_pesticides']).split(',')])
    
    # Calculate average properties
    avg_properties = {
        'pH': soil_data['pH'].mean(),
        'nitrogen': soil_data['nitrogen'].mean(),
        'phosphorus': soil_data['phosphorus'].mean(),
        'potassium': soil_data['potassium'].mean(),
        'moisture': soil_data['moisture'].mean()
    }
    
    soil_recommendations[soil_type] = {
        'crops': list(crops),
        'pesticides': list(pesticides),
        'properties': avg_properties
    }

# Pydantic models
class SoilAnalysisResponse(BaseModel):
    soil_type: str
    confidence: float
    recommended_crops: List[str]
    recommended_pesticides: List[str]
    soil_properties: Dict[str, float]
    analysis_details: Dict[str, Any]

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Agriculture Soil Analysis API (Simple Version)",
        "version": "1.0.0",
        "note": "This version uses rule-based analysis instead of ML model",
        "endpoints": {
            "analyze_soil": "/analyze-soil",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "available_soil_types": list(soil_recommendations.keys()),
        "total_samples": len(df)
    }

@app.post("/analyze-soil", response_model=SoilAnalysisResponse)
async def analyze_soil(file: UploadFile = File(...)):
    """
    Analyze soil from uploaded image (rule-based analysis)
    """
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Simple rule-based analysis based on image characteristics
        # This is a simplified version - in reality, you'd use ML model
        soil_type, confidence = analyze_image_simple(image)
        
        # Get recommendations
        recommendations = soil_recommendations.get(soil_type, {
            'crops': ['General crops'],
            'pesticides': ['General pesticides'],
            'properties': {'pH': 7.0, 'nitrogen': 50.0, 'phosphorus': 30.0, 'potassium': 40.0, 'moisture': 25.0}
        })
        
        # Create analysis details
        analysis_details = {
            "prediction_confidence": confidence,
            "model_version": "simple-rule-based",
            "analysis_timestamp": pd.Timestamp.now().isoformat(),
            "recommended_actions": get_recommended_actions(soil_type, recommendations)
        }
        
        return SoilAnalysisResponse(
            soil_type=soil_type,
            confidence=confidence,
            recommended_crops=recommendations["crops"],
            recommended_pesticides=recommendations["pesticides"],
            soil_properties=recommendations["properties"],
            analysis_details=analysis_details
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error analyzing soil: {str(e)}")

def analyze_image_simple(image):
    """Simple rule-based soil type analysis based on image characteristics"""
    # Convert to numpy array
    img_array = np.array(image)
    
    # Calculate average color
    avg_color = np.mean(img_array, axis=(0, 1))
    r, g, b = avg_color
    
    # Simple rules based on color characteristics
    if r > g and r > b and r > 150:  # Reddish
        soil_type = "Red"
        confidence = 0.85
    elif r < 100 and g < 100 and b < 100:  # Dark
        soil_type = "Black"
        confidence = 0.80
    elif r > 200 and g > 180 and b > 150:  # Light/Sandy
        soil_type = "Sandy"
        confidence = 0.75
    elif r > g and r > b and 100 < r < 150:  # Brownish
        soil_type = "Clayey"
        confidence = 0.70
    elif 100 < r < 150 and 100 < g < 150 and 100 < b < 150:  # Balanced
        soil_type = "Loamy"
        confidence = 0.75
    elif r < 120 and g < 120 and b < 120:  # Dark organic
        soil_type = "Peaty"
        confidence = 0.70
    else:  # Default
        soil_type = "Saline"
        confidence = 0.65
    
    return soil_type, confidence

def get_recommended_actions(soil_type: str, recommendations: Dict[str, Any]) -> List[str]:
    """Get recommended actions based on soil analysis"""
    actions = []
    
    # pH-based recommendations
    ph = recommendations["properties"]["pH"]
    if ph < 6.0:
        actions.append("Consider adding lime to increase pH")
    elif ph > 8.0:
        actions.append("Consider adding sulfur to decrease pH")
    
    # Nutrient-based recommendations
    nitrogen = recommendations["properties"]["nitrogen"]
    if nitrogen < 30:
        actions.append("Add nitrogen-rich fertilizers")
    elif nitrogen > 70:
        actions.append("Nitrogen levels are high, monitor plant growth")
    
    # Moisture-based recommendations
    moisture = recommendations["properties"]["moisture"]
    if moisture < 15:
        actions.append("Increase irrigation frequency")
    elif moisture > 35:
        actions.append("Improve drainage to prevent waterlogging")
    
    # Soil type specific actions
    if soil_type == "Sandy":
        actions.append("Add organic matter to improve water retention")
    elif soil_type == "Clayey":
        actions.append("Add sand or organic matter to improve drainage")
    elif soil_type == "Saline":
        actions.append("Consider soil leaching to reduce salt content")
    
    return actions

@app.get("/soil-types")
async def get_soil_types():
    """Get available soil types"""
    return {
        "soil_types": list(soil_recommendations.keys()),
        "count": len(soil_recommendations)
    }

@app.get("/crop-recommendations/{soil_type}")
async def get_crop_recommendations(soil_type: str):
    """Get crop recommendations for a specific soil type"""
    # Convert to proper case (first letter uppercase, rest lowercase)
    soil_type = soil_type.capitalize()
    
    if soil_type not in soil_recommendations:
        available_types = list(soil_recommendations.keys())
        raise HTTPException(
            status_code=404, 
            detail=f"Soil type '{soil_type}' not found. Available types: {available_types}"
        )
    
    recommendations = soil_recommendations[soil_type]
    return {
        "soil_type": soil_type,
        "recommended_crops": recommendations["crops"],
        "recommended_pesticides": recommendations["pesticides"],
        "soil_properties": recommendations["properties"]
    }

@app.get("/dataset-stats")
async def get_dataset_stats():
    """Get dataset statistics"""
    # Convert numpy types to Python native types for JSON serialization
    soil_type_counts = df['soil_type'].value_counts()
    
    stats = {
        "total_samples": int(len(df)),
        "soil_type_distribution": {str(k): int(v) for k, v in soil_type_counts.items()},
        "average_properties": {
            "pH": float(df['pH'].mean()),
            "nitrogen": float(df['nitrogen'].mean()),
            "phosphorus": float(df['phosphorus'].mean()),
            "potassium": float(df['potassium'].mean()),
            "moisture": float(df['moisture'].mean())
        },
        "property_ranges": {
            "pH": {"min": float(df['pH'].min()), "max": float(df['pH'].max())},
            "nitrogen": {"min": float(df['nitrogen'].min()), "max": float(df['nitrogen'].max())},
            "phosphorus": {"min": float(df['phosphorus'].min()), "max": float(df['phosphorus'].max())},
            "potassium": {"min": float(df['potassium'].min()), "max": float(df['potassium'].max())},
            "moisture": {"min": float(df['moisture'].min()), "max": float(df['moisture'].max())}
        }
    }
    
    return stats

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
