#!/usr/bin/env python3
"""
Quick Start Script for AI Agriculture Soil Analysis System
This script helps you get started quickly without TensorFlow dependencies.
"""

import subprocess
import sys
import os
import time

def install_basic_dependencies():
    """Install basic dependencies without TensorFlow"""
    print("Installing basic dependencies...")
    
    basic_packages = [
        "fastapi==0.104.1",
        "uvicorn==0.24.0", 
        "pandas==2.1.4",
        "numpy==1.24.3",
        "Pillow==10.1.0",
        "python-multipart==0.0.6",
        "pydantic==2.5.0",
        "requests==2.31.0"
    ]
    
    for package in basic_packages:
        try:
            print(f"Installing {package}...")
            subprocess.run([sys.executable, "-m", "pip", "install", package], 
                         check=True, capture_output=True)
            print(f"✓ {package} installed")
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed to install {package}: {e}")
            return False
    
    return True

def start_simple_server():
    """Start the simplified API server"""
    print("\nStarting simplified API server...")
    print("This version uses rule-based analysis instead of ML model")
    print("Server will be available at: http://localhost:8000")
    print("API documentation: http://localhost:8000/docs")
    print("\nPress Ctrl+C to stop the server")
    
    try:
        subprocess.run([sys.executable, "main_simple.py"])
    except KeyboardInterrupt:
        print("\nServer stopped.")
    except Exception as e:
        print(f"Error starting server: {e}")

def test_simple_api():
    """Test the simplified API"""
    print("\nTesting simplified API...")
    try:
        subprocess.run([sys.executable, "test_simple.py"], timeout=30)
    except subprocess.TimeoutExpired:
        print("API test timed out")
    except Exception as e:
        print(f"Error testing API: {e}")

def main():
    """Main function"""
    print("🌱 AI Agriculture Soil Analysis System - Quick Start")
    print("=" * 60)
    
    # Check if we're in the right directory
    if not os.path.exists("data/sample_soil_dataset.csv"):
        print("✗ Please run this script from the backend directory")
        print("Expected file: data/sample_soil_dataset.csv")
        sys.exit(1)
    
    print("This quick start will:")
    print("1. Install basic dependencies (without TensorFlow)")
    print("2. Start a simplified API server")
    print("3. Test the API endpoints")
    print("\nNote: This version uses rule-based analysis instead of ML model")
    print("For full ML functionality, install TensorFlow separately")
    
    choice = input("\nContinue? (y/n): ").strip().lower()
    if choice != 'y':
        print("Exiting...")
        sys.exit(0)
    
    # Install dependencies
    if not install_basic_dependencies():
        print("Failed to install dependencies. Please check the error messages above.")
        sys.exit(1)
    
    print("\n✓ Basic dependencies installed successfully!")
    
    # Ask what to do next
    print("\nWhat would you like to do?")
    print("1. Start the simplified API server")
    print("2. Test the API")
    print("3. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        
        if choice == "1":
            start_simple_server()
            break
        elif choice == "2":
            test_simple_api()
            break
        elif choice == "3":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
