#!/bin/bash
echo "========================================"
echo "Ad Break Forecasting Dashboard"
echo "========================================"
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt
echo ""
echo "Installing ad_forecast package..."
pip install -e .
echo ""
echo "========================================"
echo "Installation complete!"
echo "========================================"
echo ""
echo "To start the dashboard, run:"
echo "  ./run.sh"
echo ""
