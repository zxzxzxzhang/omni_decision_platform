#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_visualization.py

Convenient script to start the Token Importance Visualization application.
"""

import os
import sys
import webbrowser
from threading import Timer

def open_browser():
    """Open application in default browser"""
    webbrowser.open('http://localhost:5000')

if __name__ == "__main__":
    # Check dependencies
    try:
        import flask
        import torch
        import transformers
        import pandas
    except ImportError as e:
        print(f"Error: Missing required dependencies ({e}).")
        print("Please run the following command to install required dependencies:")
        print("pip install flask torch transformers pandas")
        sys.exit(1)
    
    # Start application
    print("Starting Token Importance Visualization application...")
    print("Access in browser: http://localhost:5000")
    
    # Automatically open browser after 1 second delay
    Timer(1.0, open_browser).start()
    
    # Import and run Flask application
    from app import app
    app.run(debug=True, host='0.0.0.0', port=5000)
