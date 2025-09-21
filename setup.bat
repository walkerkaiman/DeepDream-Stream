@echo off
echo DeepDream Stream - Production Setup
echo.

echo Creating virtual environment with Python 3.11...
python3.11 -m venv venv

echo Activating environment...
call venv\Scripts\activate.bat

echo Installing core dependencies...
pip install --upgrade pip

echo Installing PyTorch with CUDA support for GPU acceleration...
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

echo Installing GUI and processing libraries...
pip install PyQt6 opencv-python python-osc Pillow

echo.
echo Setup complete!
echo.
echo To run: run.bat
echo To install NDI support: pip install git+https://github.com/buresu/PyNDI.git
echo.
pause
