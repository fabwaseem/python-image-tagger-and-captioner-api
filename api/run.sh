#!/bin/bash
# Run the Image Classification API server

# Load environment variables from .env if it exists
if [ -f "api/.env" ]; then
    export $(cat api/.env | grep -v '^#' | xargs)
fi

# Run the FastAPI server
cd "$(dirname "$0")/.." || exit
python -m uvicorn api.main:app --host "${API_HOST:-0.0.0.0}" --port "${API_PORT:-8000}" --reload
