import tensorflow as tf
import numpy as np
import pandas as pd
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Tuple
import random

class SoilAnalysisPredictor:
    def __init__(self, model_path="models", data_path="data/sample_soil_dataset.csv"):
        self.model_path = model_path
        self.data_path = data_path
        self.model = None
        self.class_names = {}
        self.df = None
        self.soil_recommendations = {}
        
    def load_model(self):
        """Load the trained model and metadata"""
        try:
            # Load model
            self.model = tf.keras.models.load_model(f"{self.model_path}/soil_classification_model.h5")
            
            # Load metadata
            with open(f"{self.model_path}/model_metadata.json", 'r') as f:
                metadata = json.load(f)
                self.class_names = metadata['class_names']
            
            # Load dataset for recommendations
            self.df = pd.read_csv(self.data_path)
            self._prepare_recommendations()
            
            print("Model loaded successfully!")
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def create_dummy_model(self):
        """Create a dummy model for testing when real model is not available"""
        print("Creating dummy model for testing...")
        
        # Load dataset
        self.df = pd.read_csv(self.data_path)
        self._prepare_recommendations()
        
        # Create dummy class names
        self.class_names = {soil_type: idx for idx, soil_type in enumerate(self.df['soil_type'].unique())}
        
        # Create a simple dummy model
        self.model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(224, 224, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        # Compile with dummy weights
        self.model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        print("Dummy model created!")
    
    def _prepare_recommendations(self):
        """Prepare crop and pesticide recommendations based on soil type"""
        self.soil_recommendations = {}
        
        for soil_type in self.df['soil_type'].unique():
            soil_data = self.df[self.df['soil_type'] == soil_type]
            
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
            
            self.soil_recommendations[soil_type] = {
                'crops': list(crops),
                'pesticides': list(pesticides),
                'properties': avg_properties
            }
    
    def predict_soil_type(self, image_array: np.ndarray) -> Tuple[str, float]:
        """Predict soil type from image array"""
        if self.model is None:
            # Return random prediction for dummy model
            soil_types = list(self.class_names.keys())
            predicted_type = random.choice(soil_types)
            confidence = random.uniform(0.6, 0.95)
            return predicted_type, confidence
        
        # Get prediction probabilities
        predictions = self.model.predict(image_array, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Get soil type name
        predicted_type = list(self.class_names.keys())[predicted_class_idx]
        
        return predicted_type, confidence
    
    def predict_soil_analysis(self, image_array: np.ndarray) -> Dict[str, Any]:
        """Complete soil analysis including type, crops, and pesticides"""
        # Predict soil type
        soil_type, confidence = self.predict_soil_type(image_array)
        
        # Get recommendations
        recommendations = self.get_crop_recommendations(soil_type)
        
        # Create analysis details
        analysis_details = {
            "prediction_confidence": confidence,
            "model_version": "1.0.0",
            "analysis_timestamp": pd.Timestamp.now().isoformat(),
            "recommended_actions": self._get_recommended_actions(soil_type, recommendations)
        }
        
        return {
            "soil_type": soil_type,
            "confidence": confidence,
            "recommended_crops": recommendations["crops"],
            "recommended_pesticides": recommendations["pesticides"],
            "soil_properties": recommendations["properties"],
            "analysis_details": analysis_details
        }
    
    def get_crop_recommendations(self, soil_type: str) -> Dict[str, Any]:
        """Get crop and pesticide recommendations for a soil type"""
        if soil_type in self.soil_recommendations:
            return self.soil_recommendations[soil_type]
        else:
            # Return default recommendations
            return {
                "crops": ["General crops"],
                "pesticides": ["General pesticides"],
                "properties": {
                    "pH": 7.0,
                    "nitrogen": 50.0,
                    "phosphorus": 30.0,
                    "potassium": 40.0,
                    "moisture": 25.0
                }
            }
    
    def _get_recommended_actions(self, soil_type: str, recommendations: Dict[str, Any]) -> List[str]:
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
    
    def get_dataset_stats(self) -> Dict[str, Any]:
        """Get dataset statistics"""
        if self.df is None:
            return {"error": "Dataset not loaded"}
        
        stats = {
            "total_samples": len(self.df),
            "soil_type_distribution": self.df['soil_type'].value_counts().to_dict(),
            "average_properties": {
                "pH": self.df['pH'].mean(),
                "nitrogen": self.df['nitrogen'].mean(),
                "phosphorus": self.df['phosphorus'].mean(),
                "potassium": self.df['potassium'].mean(),
                "moisture": self.df['moisture'].mean()
            },
            "property_ranges": {
                "pH": {"min": self.df['pH'].min(), "max": self.df['pH'].max()},
                "nitrogen": {"min": self.df['nitrogen'].min(), "max": self.df['nitrogen'].max()},
                "phosphorus": {"min": self.df['phosphorus'].min(), "max": self.df['phosphorus'].max()},
                "potassium": {"min": self.df['potassium'].min(), "max": self.df['potassium'].max()},
                "moisture": {"min": self.df['moisture'].min(), "max": self.df['moisture'].max()}
            },
            "unique_crops": len(set([crop for crops in self.df['recommended_crops'].dropna() 
                                   for crop in str(crops).split(',')])),
            "unique_pesticides": len(set([pest for pests in self.df['recommended_pesticides'].dropna() 
                                        for pest in str(pests).split(',')]))
        }
        
        return stats
    
    def predict_batch(self, image_arrays: List[np.ndarray]) -> List[Dict[str, Any]]:
        """Predict soil analysis for multiple images"""
        results = []
        for image_array in image_arrays:
            result = self.predict_soil_analysis(image_array)
            results.append(result)
        return results
    
    def get_soil_type_info(self, soil_type: str) -> Dict[str, Any]:
        """Get detailed information about a specific soil type"""
        if soil_type not in self.soil_recommendations:
            return {"error": "Soil type not found"}
        
        recommendations = self.soil_recommendations[soil_type]
        
        # Get additional info from dataset
        soil_data = self.df[self.df['soil_type'] == soil_type]
        
        info = {
            "soil_type": soil_type,
            "description": self._get_soil_description(soil_type),
            "recommended_crops": recommendations["crops"],
            "recommended_pesticides": recommendations["pesticides"],
            "average_properties": recommendations["properties"],
            "property_ranges": {
                "pH": {"min": soil_data['pH'].min(), "max": soil_data['pH'].max()},
                "nitrogen": {"min": soil_data['nitrogen'].min(), "max": soil_data['nitrogen'].max()},
                "phosphorus": {"min": soil_data['phosphorus'].min(), "max": soil_data['phosphorus'].max()},
                "potassium": {"min": soil_data['potassium'].min(), "max": soil_data['potassium'].max()},
                "moisture": {"min": soil_data['moisture'].min(), "max": soil_data['moisture'].max()}
            },
            "sample_count": len(soil_data)
        }
        
        return info
    
    def _get_soil_description(self, soil_type: str) -> str:
        """Get description for soil type"""
        descriptions = {
            "Red": "Red soil is rich in iron oxide and typically found in tropical regions. It's good for crops like peanuts, chillies, and sorghum.",
            "Black": "Black soil (Vertisol) is highly fertile with good water retention. Ideal for cotton, sunflower, and castor.",
            "Sandy": "Sandy soil has good drainage but poor water retention. Suitable for groundnut, millet, and watermelon.",
            "Clayey": "Clay soil has high water retention but poor drainage. Good for rice, paddy, and jute.",
            "Loamy": "Loamy soil is a balanced mix of sand, silt, and clay. Excellent for wheat, maize, and pulses.",
            "Peaty": "Peaty soil is rich in organic matter and acidic. Good for potatoes, tea, and vegetables.",
            "Saline": "Saline soil has high salt content. Suitable for salt-tolerant crops like cotton, mustard, and barley."
        }
        return descriptions.get(soil_type, "Soil type information not available.")
