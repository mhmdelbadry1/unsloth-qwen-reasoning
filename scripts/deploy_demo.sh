#!/bin/bash
# ============================================================================
# 🚀 DEEP REASONING MODEL - DEMO LAUNCHER
# ============================================================================

echo "✅ Environment activated"

# Launch Streamlit App (models load automatically)
echo "🎨 Starting Deep Reasoning AI..."
echo "⏳ Models will load on first launch (may take 1-2 minutes)"
streamlit run app/streamlit_app.py --server.port 8501 --server.headless true

echo "============================================================================"
echo "   Demo stopped."
echo "============================================================================"
