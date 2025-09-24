# AI Agriculture Soil Analysis System

A comprehensive soil analysis system that uses machine learning to predict soil type, recommend crops, and suggest appropriate pesticides based on soil images and properties.

## Features

- **Soil Type Classification**: Predict soil type from images using deep learning
- **Crop Recommendations**: Get crop suggestions based on soil type and properties
- **Pesticide Suggestions**: Recommend appropriate pesticides for the soil type
- **Soil Property Analysis**: Analyze pH, nitrogen, phosphorus, potassium, and moisture levels
- **RESTful API**: Easy-to-use FastAPI endpoints for integration
- **Batch Processing**: Analyze multiple soil samples at once

## Installation

1. **Install Python dependencies**:
```bash
pip install -r requirements.txt
```

2. **Prepare the dataset**:
   - The dataset is already provided in `data/sample_soil_dataset.csv`
   - The training script will create dummy images for demonstration

## Usage

### 1. Train the Model

```bash
python train_model.py
```

This will:
- Load the dataset from `data/sample_soil_dataset.csv`
- Create dummy images for training (since we don't have actual soil images)
- Train a ResNet50-based model for soil classification
- Save the trained model to `models/` directory

### 2. Start the API Server

```bash
python main.py
```

The API will be available at `http://localhost:8000`

### 3. Test the API

```bash
python test_api.py
```

## API Endpoints

### Core Endpoints

- `GET /` - API information and available endpoints
- `GET /health` - Health check and model status
- `POST /analyze-soil` - Analyze soil from uploaded image file
- `POST /analyze-soil-base64` - Analyze soil from base64 encoded image
- `POST /batch-analyze` - Analyze multiple soil images

### Information Endpoints

- `GET /soil-types` - Get available soil types
- `GET /crop-recommendations/{soil_type}` - Get recommendations for specific soil type
- `GET /dataset-stats` - Get dataset statistics

## API Usage Examples

### 1. Analyze Soil from Image File

```python
import requests

# Upload image file
with open('soil_image.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8000/analyze-soil', files=files)
    result = response.json()

print(f"Soil Type: {result['soil_type']}")
print(f"Confidence: {result['confidence']}")
print(f"Recommended Crops: {result['recommended_crops']}")
print(f"Recommended Pesticides: {result['recommended_pesticides']}")
```

### 2. Analyze Soil from Base64 Image

```python
import requests
import base64

# Read and encode image
with open('soil_image.jpg', 'rb') as f:
    image_data = base64.b64encode(f.read()).decode('utf-8')

# Send request
data = {'image_data': image_data}
response = requests.post('http://localhost:8000/analyze-soil-base64', json=data)
result = response.json()
```

### 3. Get Crop Recommendations

```python
import requests

# Get recommendations for Red soil
response = requests.get('http://localhost:8000/crop-recommendations/Red')
recommendations = response.json()

print(f"Recommended Crops: {recommendations['recommended_crops']}")
print(f"Recommended Pesticides: {recommendations['recommended_pesticides']}")
```

## Dataset Information

The dataset contains 100 soil samples with the following information:

- **Soil Types**: Red, Black, Sandy, Clayey, Loamy, Peaty, Saline
- **Properties**: pH, Nitrogen, Phosphorus, Potassium, Moisture
- **Recommendations**: Crops and Pesticides for each soil type

### Sample Data Structure

```csv
image_path,soil_type,pH,nitrogen,phosphorus,potassium,moisture,recommended_crops,recommended_pesticides
dataset/images/soil_1.jpg,Red,5.6,50,23,24,14,"Chillies, Peanuts","Copper Oxychloride, Deltamethrin"
```

## Model Architecture

- **Base Model**: ResNet50 (pre-trained on ImageNet)
- **Input Size**: 224x224x3 (RGB images)
- **Output**: 7 soil type classes
- **Augmentation**: Rotation, zoom, flip, brightness adjustment
- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy

## Response Format

```json
{
  "soil_type": "Red",
  "confidence": 0.85,
  "recommended_crops": ["Chillies", "Peanuts", "Sorghum"],
  "recommended_pesticides": ["Copper Oxychloride", "Deltamethrin"],
  "soil_properties": {
    "pH": 5.6,
    "nitrogen": 50.0,
    "phosphorus": 23.0,
    "potassium": 24.0,
    "moisture": 14.0
  },
  "analysis_details": {
    "prediction_confidence": 0.85,
    "model_version": "1.0.0",
    "analysis_timestamp": "2024-01-01T12:00:00",
    "recommended_actions": [
      "Consider adding lime to increase pH",
      "Add organic matter to improve water retention"
    ]
  }
}
```

## Development

### Project Structure

```
backend/
├── data/
│   └── sample_soil_dataset.csv
├── models/
│   ├── soil_classification_model.h5
│   └── model_metadata.json
├── main.py                 # FastAPI application
├── train_model.py          # Model training script
├── model_utils.py          # Model utilities and inference
├── test_api.py            # API testing script
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

### Adding New Soil Types

1. Update the dataset in `data/sample_soil_dataset.csv`
2. Retrain the model using `python train_model.py`
3. The API will automatically use the new soil types

### Customizing Recommendations

Edit the `_prepare_recommendations()` method in `model_utils.py` to customize crop and pesticide recommendations.

## Troubleshooting

### Common Issues

1. **Model not found**: Run `python train_model.py` first
2. **Import errors**: Install dependencies with `pip install -r requirements.txt`
3. **Memory issues**: Reduce batch size in training script
4. **API connection errors**: Ensure the server is running on port 8000

### Logs

Check the console output for detailed error messages and training progress.

## License

This project is for educational and research purposes.
