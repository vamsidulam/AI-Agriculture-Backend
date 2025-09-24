import requests
import json
import base64
from PIL import Image
import io
import numpy as np

def create_test_image():
    """Create a test image for API testing"""
    # Create a simple test image
    img = Image.new('RGB', (224, 224), color='red')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes.getvalue()

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:8000"
    
    print("Testing AI Agriculture Soil Analysis API...")
    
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
    
    # Test soil analysis with file upload
    print("\n5. Testing soil analysis with file upload...")
    try:
        test_image = create_test_image()
        files = {"file": ("test_soil.jpg", test_image, "image/jpeg")}
        response = requests.post(f"{base_url}/analyze-soil", files=files)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test soil analysis with base64
    print("\n6. Testing soil analysis with base64...")
    try:
        test_image = create_test_image()
        image_base64 = base64.b64encode(test_image).decode('utf-8')
        data = {"image_data": image_base64}
        response = requests.post(f"{base_url}/analyze-soil-base64", json=data)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test crop recommendations
    print("\n7. Testing crop recommendations...")
    try:
        response = requests.get(f"{base_url}/crop-recommendations/Red")
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_api()
