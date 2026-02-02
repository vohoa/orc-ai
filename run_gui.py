#!/usr/bin/env python3
"""
OCR AI - Desktop GUI Launcher
Run this script to start the PyQt6 GUI application
"""
import sys
import os

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Check dependencies
def check_dependencies():
    """Check and install required dependencies"""
    missing = []
    
    try:
        import PyQt6
    except ImportError:
        missing.append("PyQt6")
    
    try:
        import pdfplumber
    except ImportError:
        missing.append("pdfplumber")
    
    try:
        import httpx
    except ImportError:
        missing.append("httpx")
    
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Installing...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
        print("Dependencies installed successfully!")

if __name__ == "__main__":
    check_dependencies()
    
    from app.gui.main_window import main
    main()
