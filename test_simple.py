import requests
import json
import base64
from PIL import Image
import io
import numpy as np

def create_test_image(color='red'):
    """Create a test image for API testing"""
    # Create a simple test image with specified color
    colors = {
        'red': (255, 0, 0),
        'black': (0, 0, 0),
        'sandy': (238, 203, 173),
        'brown': (139, 69, 19),
        'gray': (128, 128, 128)
    }
    
    img = Image.new('RGB', (224, 224), color=colors.get(color, (255, 0, 0)))
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes.getvalue()

def test_simple_api():
    """Test the simplified API endpoints"""
    base_url = "http://localhost:8000"
    
    print("Testing AI Agriculture Soil Analysis API (Simple Version)...")
    
    # Test health endpoint
    print("\n1. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test root endpoint
    print("\n2. Testing root endpoint...")
    try:
        response = requests.get(f"{base_url}/")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test soil types endpoint
    print("\n3. Testing soil types endpoint...")
    try:
        response = requests.get(f"{base_url}/soil-types")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test dataset stats
    print("\n4. Testing dataset stats endpoint...")
    try:
        response = requests.get(f"{base_url}/dataset-stats")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test soil analysis with different colored images
    print("\n5. Testing soil analysis with different colored images...")
    
    test_colors = ['red', 'black', 'sandy', 'brown', 'gray']
    
    for color in test_colors:
        print(f"\nTesting with {color} image:")
        try:
            test_image = create_test_image(color)
            files = {"file": (f"test_soil_{color}.jpg", test_image, "image/jpeg")}
            response = requests.post(f"{base_url}/analyze-soil", files=files)
            print(f"Status: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"Soil Type: {result['soil_type']}")
                print(f"Confidence: {result['confidence']:.2f}")
                print(f"Recommended Crops: {result['recommended_crops'][:3]}...")  # Show first 3
                print(f"Recommended Pesticides: {result['recommended_pesticides'][:3]}...")  # Show first 3
            else:
                print(f"Error: {response.text}")
        except Exception as e:
            print(f"Error: {e}")
    
    # Test crop recommendations
    print("\n6. Testing crop recommendations...")
    soil_types = ['Red', 'Black', 'Sandy', 'Clayey', 'Loamy']
    
    for soil_type in soil_types:
        try:
            response = requests.get(f"{base_url}/crop-recommendations/{soil_type}")
            print(f"\n{soil_type} soil:")
            print(f"Status: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"Crops: {result['recommended_crops'][:3]}...")
                print(f"Pesticides: {result['recommended_pesticides'][:3]}...")
            else:
                print(f"Error: {response.text}")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    test_simple_api()
