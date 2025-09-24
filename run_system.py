#!/usr/bin/env python3
"""
AI Agriculture Soil Analysis System - Startup Script
This script helps you get started with the soil analysis system.
"""

import os
import sys
import subprocess
import time
import requests
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    print("Checking dependencies...")
    
    required_packages = [
        'tensorflow', 'fastapi', 'uvicorn', 'pandas', 
        'numpy', 'PIL', 'scikit-learn', 'matplotlib'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"✗ {package} - Missing")
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    
    print("All dependencies are installed!")
    return True

def train_model():
    """Train the soil classification model"""
    print("\nTraining the soil classification model...")
    print("This may take a few minutes...")
    
    try:
        result = subprocess.run([sys.executable, "train_model.py"], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print("✓ Model training completed successfully!")
            return True
        else:
            print(f"✗ Model training failed: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("✗ Model training timed out")
        return False
    except Exception as e:
        print(f"✗ Error during model training: {e}")
        return False

def start_api_server():
    """Start the FastAPI server"""
    print("\nStarting API server...")
    print("Server will be available at: http://localhost:8000")
    print("API documentation: http://localhost:8000/docs")
    print("\nPress Ctrl+C to stop the server")
    
    try:
        subprocess.run([sys.executable, "main.py"])
    except KeyboardInterrupt:
        print("\nServer stopped.")
    except Exception as e:
        print(f"Error starting server: {e}")

def test_api():
    """Test the API endpoints"""
    print("\nTesting API endpoints...")
    
    try:
        result = subprocess.run([sys.executable, "test_api.py"], 
                              capture_output=True, text=True, timeout=30)
        
        if result.returncode == 0:
            print("✓ API tests completed successfully!")
            print(result.stdout)
        else:
            print(f"✗ API tests failed: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        print("✗ API tests timed out")
    except Exception as e:
        print(f"✗ Error during API testing: {e}")

def main():
    """Main function"""
    print("🌱 AI Agriculture Soil Analysis System")
    print("=" * 50)
    
    # Check if we're in the right directory
    if not os.path.exists("data/sample_soil_dataset.csv"):
        print("✗ Please run this script from the backend directory")
        print("Expected file: data/sample_soil_dataset.csv")
        sys.exit(1)
    
    # Check dependencies
    if not check_dependencies():
        print("\nPlease install missing dependencies and try again.")
        sys.exit(1)
    
    # Check if model exists
    model_path = "models/soil_classification_model.h5"
    if not os.path.exists(model_path):
        print(f"\nModel not found at {model_path}")
        print("Training model...")
        if not train_model():
            print("Failed to train model. Please check the error messages above.")
            sys.exit(1)
    else:
        print(f"\n✓ Model found at {model_path}")
    
    # Ask user what to do
    print("\nWhat would you like to do?")
    print("1. Start the API server")
    print("2. Test the API")
    print("3. Retrain the model")
    print("4. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "1":
            start_api_server()
            break
        elif choice == "2":
            test_api()
            break
        elif choice == "3":
            if train_model():
                print("Model retrained successfully!")
            break
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
