#!/usr/bin/env python3
"""
Quick Setup & Test Script
Validates environment and dependencies
"""

import subprocess
import sys
import os

def run_command(cmd, description):
    """Run a command and report status."""
    print(f"\n{description}...")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print(f"{description} successful")
            return True
        else:
            print(f"{description} failed:")
            print(result.stderr)
            return False
    except subprocess.TimeoutExpired:
        print(f"{description} timed out")
        return False
    except Exception as e:
        print(f"{description} error: {e}")
        return False

def main():
    print("\n" + "="*60)
    print("Face Recognition - Quick Setup")
    print("="*60)
    
    # Check Python version
    print(f"\n🐍 Python {sys.version.split()[0]}")
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        return False
    
    # Install dependencies
    if not run_command(
        "pip install -r requirements.txt",
        "Installing dependencies"
    ):
        print("\nTry: pip install --upgrade pip")
        return False
    
    # Verify imports
    print("\nVerifying required packages...")
    missing = []
    for pkg, name in [("cv2", "opencv-python"), ("numpy", "numpy")]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(name)

    if missing:
        print("Missing packages:", ", ".join(missing))
        return False
    else:
        print("Required packages available")
    
    # Check dataset structure
    print("\n📁 Checking dataset structure...")
    if not os.path.exists("dataset"):
        print("⚠️  dataset/ folder not found. Creating...")
        os.makedirs("dataset", exist_ok=True)
        print("   Add person folders: dataset/John/, dataset/Jane/, etc.")
        print("   Add at least 5 images per person (.jpg or .png)")
        return False
    
    people = [d for d in os.listdir("dataset") 
              if os.path.isdir(os.path.join("dataset", d))]
    
    if not people:
        print("⚠️  No person folders found in dataset/")
        print("   Create folders like: dataset/Varun/")
        return False
    
    print(f"✅ Found {len(people)} person(s): {people}")
    
    # Summary
    print("\n" + "="*60)
    print("Environment ready")
    print("="*60)
    print("Next steps:")
    print("  1. python train.py         # Generate encodings")
    print("  2. python recognize.py     # Run recognition (press Q to quit)")
    print("See README.md for documentation")
    print("="*60 + "\n")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
