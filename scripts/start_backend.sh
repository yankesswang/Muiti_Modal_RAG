#!/bin/bash

# Startup script for Backend Server

echo "=========================================="
echo "  Multimodal RAG Backend Server"
echo "=========================================="
echo ""

# Check if in correct directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Check Python
echo "[1/3] Checking Python..."
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi
echo "✓ Python found: $(python3 --version)"

# Load environment variables if .env exists
if [ -f ".env" ]; then
    echo ""
    echo "Loading environment from .env file..."
    export $(cat .env | grep -v '^#' | xargs)
fi

# Start server
echo ""
echo "[3/3] Starting backend server..."
echo ""
echo "Server will be available at:"
echo "  API: http://localhost:${PORT:-8000}"
echo "  Docs: http://localhost:${PORT:-8000}/docs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

uv run python -m src.api.server
