#!/bin/bash
# Launcher script for AI Generator

cd "$(dirname "$0")"

# Activate virtual environment
source venv/bin/activate

# Run the application
python3 ai_app.py