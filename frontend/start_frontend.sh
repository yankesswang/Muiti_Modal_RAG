#!/bin/bash

# Startup script for Frontend Application

echo "=========================================="
echo "  Multimodal RAG Frontend App"
echo "=========================================="
echo ""

# Check if in correct directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check Node.js
echo "[1/2] Checking Node.js..."
if ! command -v node &> /dev/null; then
    echo "Error: Node.js is not installed"
    exit 1
fi
echo "✓ Node.js found: $(node --version)"

# Install dependencies if needed
echo ""
echo "[2/2] Checking dependencies..."
if [ ! -d "electron/node_modules" ]; then
    echo "Installing dependencies..."
    cd electron
    npm install
    cd ..
fi
echo "✓ Dependencies ready"

# Set backend URL from environment or use default
BACKEND_URL=${BACKEND_URL:-http://localhost:8000}

echo ""
echo "=========================================="
echo "  Configuration"
echo "=========================================="
echo "  Backend URL: $BACKEND_URL"
echo "=========================================="
echo ""
echo "⚠️  Make sure the backend server is running!"
echo "   Start it with: cd backend && ./start_backend.sh"
echo ""
echo "Starting frontend application..."
echo ""

# Export for Electron
export BACKEND_URL

cd electron
npm start
