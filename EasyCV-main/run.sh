#!/bin/bash

# Run the Resume Generator app on localhost

echo "🚀 Starting Resume Generator on localhost..."
echo "📝 Make sure you have installed dependencies: pip install -r requirements.txt"
echo ""

# Check if streamlit is installed
if ! command -v streamlit &> /dev/null; then
    echo "❌ Streamlit is not installed. Installing dependencies..."
    pip install -r requirements.txt
fi

# Run the app
streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501

