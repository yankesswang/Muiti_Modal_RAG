#!/bin/bash

# Start Both Backend and Frontend Servers
# This script launches both servers in separate terminal windows

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================================="
echo "  Starting Multimodal RAG System"
echo "=================================================="
echo ""

# Check if backend directory exists
if [ ! -d "backend" ]; then
    echo "Error: backend directory not found"
    exit 1
fi

# Check if frontend directory exists
if [ ! -d "frontend-app" ]; then
    echo "Error: frontend-app directory not found"
    exit 1
fi

# Detect terminal emulator
if command -v gnome-terminal &> /dev/null; then
    TERM_CMD="gnome-terminal --"
elif command -v konsole &> /dev/null; then
    TERM_CMD="konsole -e"
elif command -v xterm &> /dev/null; then
    TERM_CMD="xterm -e"
else
    echo "⚠️  No terminal emulator found."
    echo "Please start manually:"
    echo ""
    echo "Terminal 1:"
    echo "  cd $SCRIPT_DIR/backend"
    echo "  ./start_backend.sh"
    echo ""
    echo "Terminal 2:"
    echo "  cd $SCRIPT_DIR/frontend-app"
    echo "  ./start_frontend.sh"
    exit 1
fi

echo "🚀 Starting backend server in new terminal..."
$TERM_CMD bash -c "cd '$SCRIPT_DIR/backend' && ./start_backend.sh; exec bash"

echo "⏳ Waiting 5 seconds for backend to initialize..."
sleep 5

echo "🚀 Starting frontend app in new terminal..."
$TERM_CMD bash -c "cd '$SCRIPT_DIR/frontend-app' && ./start_frontend.sh; exec bash"

echo ""
echo "=================================================="
echo "  ✓ Both servers started!"
echo "=================================================="
echo ""
echo "Backend: http://localhost:8000"
echo "Frontend: Desktop application (launching...)"
echo ""
echo "API Docs: http://localhost:8000/api/docs"
echo ""
echo "To stop servers:"
echo "  - Close the terminal windows"
echo "  - Or press Ctrl+C in each terminal"
echo ""
echo "Quick Start Guide: ./QUICK_START_QUERY.md"
echo "=================================================="
