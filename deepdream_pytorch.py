#!/usr/bin/env python3
"""
DeepDream Stream - PyTorch GPU Implementation
Real-time interactive DeepDream with GPU acceleration using PyTorch
"""

import sys
import json
import threading
import time
import queue
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QSlider, QPushButton, QSpinBox, QDoubleSpinBox,
    QLineEdit, QFileDialog, QGroupBox, QTabWidget
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QMutex, QMutexLocker, pyqtSlot
from PyQt6.QtGui import QPixmap, QImage

from pythonosc import dispatcher, udp_client
from pythonosc.osc_server import BlockingOSCUDPServer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Setup PyTorch GPU
def setup_pytorch_gpu():
    """Configure PyTorch for GPU usage"""
    if torch.cuda.is_available():
        device = torch.device('cuda:0')
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"🚀 GPU acceleration enabled: {gpu_name}")
        logger.info(f"   CUDA version: {torch.version.cuda}")
        logger.info(f"   PyTorch version: {torch.__version__}")
        return device
    else:
        logger.warning("⚠️ CUDA not available, using CPU")
        return torch.device('cpu')

class DeepDreamPyTorch:
    """PyTorch-based DeepDream engine with GPU acceleration"""
    
    def __init__(self, device):
        self.device = device
        
        # Load pre-trained VGG19 model (good for DeepDream)
        self.model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.model = self.model.to(device).eval()
        
        # Freeze model parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        # Target layer for DeepDream (conv4_1 is good for detailed patterns)
        self.target_layer = 21  # conv4_1 in VGG19
        
        # Parameters
        self.octaves = 3
        self.octave_scale = 1.3
        self.step_size = 0.01
        self.iterations = 10
        self.intensity = 1.0
        
        # State
        self.previous_frame = None
        self.blend_factor = 0.5
        self.lock = QMutex()
        
        # Image preprocessing
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        logger.info("✅ PyTorch DeepDream engine initialized")
    
    def get_features(self, x, layer):
        """Extract features from specific layer"""
        for i, module in enumerate(self.model):
            x = module(x)
            if i == layer:
                return x
        return x
    
    def deepdream_step(self, img_tensor, steps, step_size):
        """Single DeepDream processing step with GPU acceleration"""
        img_tensor = img_tensor.clone().detach().requires_grad_(True)
        
        for step in range(steps):
            # Forward pass
            features = self.get_features(img_tensor, self.target_layer)
            
            # Calculate loss (maximize activations)
            loss = torch.mean(features) * self.intensity
            
            # Backward pass
            loss.backward()
            
            # Normalize gradients
            gradients = img_tensor.grad.data
            gradients = gradients / (torch.std(gradients) + 1e-8)
            
            # Update image
            img_tensor.data = img_tensor.data + gradients * step_size
            
            # Clamp values
            img_tensor.data = torch.clamp(img_tensor.data, -2.5, 2.5)
            
            # Clear gradients
            img_tensor.grad.zero_()
        
        return img_tensor
    
    def process_frame(self, input_frame: np.ndarray) -> np.ndarray:
        """Process frame through PyTorch DeepDream with GPU acceleration"""
        with QMutexLocker(self.lock):
            try:
                # Convert to tensor and move to GPU
                img = torch.from_numpy(input_frame).float() / 255.0
                img = img.permute(2, 0, 1).unsqueeze(0)  # BHWC -> BCHW
                img = self.normalize(img).to(self.device)
                
                original_size = img.shape[2:]
                
                # Process through octaves
                for octave in range(self.octaves):
                    # Scale for this octave
                    scale_factor = self.octave_scale ** (self.octaves - octave - 1)
                    new_size = [int(dim / scale_factor) for dim in original_size]
                    
                    # Resize
                    img = F.interpolate(img, size=new_size, mode='bilinear', align_corners=False)
                    
                    # Apply DeepDream
                    img = self.deepdream_step(img, self.iterations, self.step_size)
                
                # Resize back to original
                img = F.interpolate(img, size=original_size, mode='bilinear', align_corners=False)
                
                # Denormalize and convert back to numpy
                img = img * torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
                img = img + torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
                
                img = torch.clamp(img, 0, 1)
                img = img.squeeze(0).permute(1, 2, 0)  # CHW -> HWC
                result = (img.cpu().numpy() * 255).astype(np.uint8)
                
                # Blend with previous frame for evolution
                if self.previous_frame is not None and self.blend_factor > 0:
                    if result.shape == self.previous_frame.shape:
                        result = cv2.addWeighted(result, 1-self.blend_factor, 
                                               self.previous_frame, self.blend_factor, 0)
                
                self.previous_frame = result.copy()
                return result
                
            except Exception as e:
                logger.error(f"PyTorch DeepDream processing error: {e}")
                return input_frame
    
    def update_parameters(self, **kwargs):
        """Update processing parameters"""
        with QMutexLocker(self.lock):
            for key, value in kwargs.items():
                if hasattr(self, key):
                    setattr(self, key, value)
                    logger.debug(f"Updated {key} to {value}")
    
    def reset_state(self):
        """Reset evolution state"""
        with QMutexLocker(self.lock):
            self.previous_frame = None
            logger.info("DeepDream state reset")


class NDIHandler:
    """Production NDI handler with real NDI SDK integration"""
    
    def __init__(self):
        self.ndi_available = False
        self.input_enabled = False
        self.output_enabled = False
        self.input_source = ""
        self.output_name = "DeepDream_Stream"
        self.sampling_rate = 10.0
        
        # NDI objects
        self.ndi_recv = None
        self.ndi_send = None
        
        # Threading
        self.input_thread = None
        self.input_running = False
        self.input_queue = queue.Queue(maxsize=5)
        
        self._initialize_ndi()
    
    def _initialize_ndi(self):
        """Initialize NDI SDK"""
        try:
            # Try to import NDI SDK
            import NDI
            self.NDI = NDI
            
            # Initialize NDI
            if not NDI.initialize():
                raise Exception("Failed to initialize NDI")
            
            self.ndi_available = True
            logger.info("📺 NDI SDK initialized successfully")
            
        except ImportError:
            logger.warning("📺 NDI SDK not found. For professional streaming:")
            logger.warning("   1. Download NDI SDK from ndi.video/for-developers/")
            logger.warning("   2. Install the SDK")
            logger.warning("   3. pip install git+https://github.com/buresu/PyNDI.git")
            self.ndi_available = False
        except Exception as e:
            logger.error(f"NDI initialization failed: {e}")
            self.ndi_available = False
    
    def get_sources(self) -> List[str]:
        """Get available NDI sources"""
        if not self.ndi_available:
            return []
        
        try:
            finder = self.NDI.find_create_v2()
            time.sleep(1.0)  # Wait for discovery
            sources = self.NDI.find_get_current_sources(finder)
            self.NDI.find_destroy(finder)
            
            return [source.ndi_name.decode('utf-8') for source in sources]
        except Exception as e:
            logger.error(f"Error getting NDI sources: {e}")
            return []
    
    def start_input(self, source_name: str) -> bool:
        """Start NDI input stream"""
        if not self.ndi_available:
            logger.warning("NDI SDK not available")
            return False
        
        try:
            # Find the source
            finder = self.NDI.find_create_v2()
            time.sleep(1.0)
            sources = self.NDI.find_get_current_sources(finder)
            
            target_source = None
            for source in sources:
                if source.ndi_name.decode('utf-8') == source_name:
                    target_source = source
                    break
            
            if not target_source:
                self.NDI.find_destroy(finder)
                logger.error(f"NDI source '{source_name}' not found")
                return False
            
            # Create receiver
            self.ndi_recv = self.NDI.recv_create_v3(target_source)
            self.NDI.find_destroy(finder)
            
            # Start input thread
            self.input_running = True
            self.input_thread = threading.Thread(target=self._input_loop, daemon=True)
            self.input_thread.start()
            
            self.input_enabled = True
            self.input_source = source_name
            logger.info(f"📺 NDI input started: {source_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start NDI input: {e}")
            return False
    
    def start_output(self, stream_name: str) -> bool:
        """Start NDI output stream"""
        if not self.ndi_available:
            logger.warning("NDI SDK not available")
            return False
        
        try:
            # Create sender
            send_settings = self.NDI.send_create_t()
            send_settings.ndi_name = stream_name.encode('utf-8')
            self.ndi_send = self.NDI.send_create(send_settings)
            
            self.output_enabled = True
            self.output_name = stream_name
            logger.info(f"📺 NDI output started: {stream_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start NDI output: {e}")
            return False
    
    def _input_loop(self):
        """NDI input processing loop"""
        while self.input_running and self.ndi_recv:
            try:
                video_frame = self.NDI.VideoFrameV2()
                frame_type = self.NDI.recv_capture_v2(self.ndi_recv, video_frame, None, None, 1000)
                
                if frame_type == self.NDI.FRAME_TYPE_VIDEO:
                    # Convert to numpy array
                    frame_data = np.frombuffer(video_frame.p_data, dtype=np.uint8)
                    frame = frame_data.reshape((video_frame.yres, video_frame.xres, 4))  # BGRA
                    
                    # Convert BGRA to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
                    
                    # Add to queue
                    try:
                        self.input_queue.put_nowait(frame_rgb)
                    except queue.Full:
                        try:
                            self.input_queue.get_nowait()
                            self.input_queue.put_nowait(frame_rgb)
                        except queue.Empty:
                            pass
                    
                    # Free the frame
                    self.NDI.recv_free_video_v2(self.ndi_recv, video_frame)
                
                time.sleep(1.0 / self.sampling_rate)
                
            except Exception as e:
                logger.error(f"NDI input error: {e}")
                time.sleep(0.1)
    
    def get_input_frame(self) -> Optional[np.ndarray]:
        """Get latest input frame"""
        try:
            return self.input_queue.get_nowait()
        except queue.Empty:
            return None
    
    def send_output_frame(self, frame: np.ndarray):
        """Send frame to NDI output"""
        if not self.output_enabled or not self.ndi_send:
            return
        
        try:
            # Convert RGB to BGRA
            frame_bgra = cv2.cvtColor(frame, cv2.COLOR_RGB2BGRA)
            
            # Create NDI frame
            video_frame = self.NDI.VideoFrameV2()
            video_frame.xres = frame_bgra.shape[1]
            video_frame.yres = frame_bgra.shape[0]
            video_frame.FourCC = self.NDI.FOURCC_TYPE_BGRA
            video_frame.p_data = frame_bgra.ctypes.data_as(self.NDI.POINTER(self.NDI.c_uint8))
            video_frame.line_stride_in_bytes = frame_bgra.shape[1] * 4
            
            # Send frame
            self.NDI.send_send_video_v2(self.ndi_send, video_frame)
            
        except Exception as e:
            logger.error(f"NDI output error: {e}")
    
    def stop_input(self):
        """Stop NDI input"""
        self.input_running = False
        if self.input_thread:
            self.input_thread.join(timeout=1.0)
        if self.ndi_recv:
            self.NDI.recv_destroy(self.ndi_recv)
            self.ndi_recv = None
        self.input_enabled = False
    
    def stop_output(self):
        """Stop NDI output"""
        if self.ndi_send:
            self.NDI.send_destroy(self.ndi_send)
            self.ndi_send = None
        self.output_enabled = False


class OSCHandler:
    """Production OSC handler for external control"""
    
    def __init__(self, main_window, port=8000):
        self.main_window = main_window
        self.port = port
        self.server = None
        self.client = None
        self.running = False
        
        self._setup_server()
    
    def _setup_server(self):
        """Setup OSC server"""
        try:
            disp = dispatcher.Dispatcher()
            
            # Register handlers
            disp.map("/dream/reset", self._handle_reset)
            disp.map("/dream/intensity", self._handle_intensity)
            disp.map("/dream/octaves", self._handle_octaves)
            disp.map("/dream/step_size", self._handle_step_size)
            disp.map("/dream/iterations", self._handle_iterations)
            disp.map("/dream/blend_factor", self._handle_blend_factor)
            disp.map("/dream/snapshot", self._handle_snapshot)
            disp.map("/ndi/input", self._handle_ndi_input)
            disp.map("/ndi/output", self._handle_ndi_output)
            
            # Find available port
            for attempt in range(10):
                try:
                    test_port = self.port + attempt
                    self.server = BlockingOSCUDPServer(("0.0.0.0", test_port), disp)
                    self.port = test_port
                    break
                except OSError:
                    continue
            
            self.client = udp_client.SimpleUDPClient("127.0.0.1", 8001)
            
            # Start server thread
            self.running = True
            self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.server_thread.start()
            
            logger.info(f"🎛️ OSC server started on port {self.port}")
            
        except Exception as e:
            logger.error(f"OSC setup failed: {e}")
    
    def _handle_reset(self, address, *args):
        self.main_window.reset_dream()
    
    def _handle_intensity(self, address, *args):
        if args: self.main_window.set_intensity(float(args[0]))
    
    def _handle_octaves(self, address, *args):
        if args: self.main_window.set_octaves(int(args[0]))
    
    def _handle_step_size(self, address, *args):
        if args: self.main_window.set_step_size(float(args[0]))
    
    def _handle_iterations(self, address, *args):
        if args: self.main_window.set_iterations(int(args[0]))
    
    def _handle_blend_factor(self, address, *args):
        if args: self.main_window.set_blend_factor(float(args[0]))
    
    def _handle_snapshot(self, address, *args):
        self.main_window.take_snapshot()
    
    def _handle_ndi_input(self, address, *args):
        if args: self.main_window.set_ndi_input(str(args[0]))
    
    def _handle_ndi_output(self, address, *args):
        if args: self.main_window.set_ndi_output(str(args[0]))
    
    def send_message(self, address: str, value):
        """Send OSC message"""
        if self.client:
            try:
                self.client.send_message(address, value)
            except Exception as e:
                logger.error(f"OSC send error: {e}")


class ProcessingThread(QThread):
    """GPU-accelerated processing thread"""
    
    frame_ready = pyqtSignal(np.ndarray)
    fps_update = pyqtSignal(float)
    
    def __init__(self, engine: DeepDreamPyTorch, ndi_handler: NDIHandler):
        super().__init__()
        self.engine = engine
        self.ndi_handler = ndi_handler
        self.running = False
        self.input_queue = queue.Queue(maxsize=10)
        self.target_fps = 30
        
        # Performance tracking
        self.frame_times = []
        self.last_fps_update = time.time()
    
    def run(self):
        """Main GPU-accelerated processing loop"""
        self.running = True
        logger.info("🚀 GPU processing thread started")
        
        while self.running:
            try:
                start_time = time.time()
                
                # Get input frame
                input_frame = self._get_input_frame()
                
                if input_frame is not None:
                    # Process through PyTorch DeepDream on GPU
                    processed = self.engine.process_frame(input_frame)
                    
                    # Send to NDI
                    self.ndi_handler.send_output_frame(processed)
                    
                    # Update GUI
                    self.frame_ready.emit(processed)
                    
                    # Track performance
                    frame_time = time.time() - start_time
                    self.frame_times.append(frame_time)
                    
                    # Update FPS every second
                    if time.time() - self.last_fps_update > 1.0:
                        if self.frame_times:
                            avg_time = sum(self.frame_times) / len(self.frame_times)
                            fps = 1.0 / avg_time if avg_time > 0 else 0
                            self.fps_update.emit(fps)
                            self.frame_times = []
                            self.last_fps_update = time.time()
                
                # Maintain framerate
                elapsed = time.time() - start_time
                sleep_time = max(0, 1.0/self.target_fps - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                    
            except Exception as e:
                logger.error(f"Processing error: {e}")
                time.sleep(0.1)
    
    def _get_input_frame(self) -> Optional[np.ndarray]:
        """Get input frame from queue or NDI"""
        # Try queue first
        try:
            return self.input_queue.get_nowait()
        except queue.Empty:
            pass
        
        # Try NDI input
        return self.ndi_handler.get_input_frame()
    
    def add_input_frame(self, frame: np.ndarray):
        """Add frame to processing queue"""
        try:
            self.input_queue.put_nowait(frame)
        except queue.Full:
            try:
                self.input_queue.get_nowait()
                self.input_queue.put_nowait(frame)
            except queue.Empty:
                pass
    
    def stop(self):
        self.running = False


class DeepDreamGUI(QMainWindow):
    """Production GUI with GPU acceleration status"""
    
    def __init__(self):
        super().__init__()
        
        # Setup GPU device
        self.device = setup_pytorch_gpu()
        
        # Initialize components
        self.engine = DeepDreamPyTorch(self.device)
        self.ndi_handler = NDIHandler()
        self.osc_handler = OSCHandler(self)
        
        # Processing
        self.processing_thread = ProcessingThread(self.engine, self.ndi_handler)
        self.processing_thread.frame_ready.connect(self.update_preview)
        self.processing_thread.fps_update.connect(self.update_fps)
        
        # State
        self.current_frame = None
        self.config = self._load_config()
        
        self._setup_ui()
        self._apply_config()
        
        # Start processing
        self.processing_thread.start()
    
    def _setup_ui(self):
        """Setup user interface"""
        self.setWindowTitle("DeepDream Stream - GPU Accelerated")
        self.setGeometry(100, 100, 1200, 800)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QHBoxLayout(central_widget)
        
        # Controls panel
        controls = self._create_controls()
        layout.addWidget(controls, 1)
        
        # Preview panel
        preview = self._create_preview()
        layout.addWidget(preview, 2)
    
    def _create_controls(self) -> QWidget:
        """Create control panel"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Image input
        self.load_btn = QPushButton("Load Image")
        self.load_btn.clicked.connect(self.load_image)
        layout.addWidget(self.load_btn)
        
        # DeepDream parameters
        params_group = QGroupBox("DeepDream Parameters")
        params_layout = QGridLayout(params_group)
        
        # Octaves
        params_layout.addWidget(QLabel("Octaves:"), 0, 0)
        self.octaves_spin = QSpinBox()
        self.octaves_spin.setRange(1, 6)
        self.octaves_spin.setValue(3)
        self.octaves_spin.valueChanged.connect(self.on_octaves_changed)
        params_layout.addWidget(self.octaves_spin, 0, 1)
        
        # Step size
        params_layout.addWidget(QLabel("Step Size:"), 1, 0)
        self.step_size_spin = QDoubleSpinBox()
        self.step_size_spin.setRange(0.001, 0.1)
        self.step_size_spin.setSingleStep(0.001)
        self.step_size_spin.setDecimals(4)
        self.step_size_spin.setValue(0.01)
        self.step_size_spin.valueChanged.connect(self.on_step_size_changed)
        params_layout.addWidget(self.step_size_spin, 1, 1)
        
        # Iterations
        params_layout.addWidget(QLabel("Iterations:"), 2, 0)
        self.iterations_spin = QSpinBox()
        self.iterations_spin.setRange(1, 50)
        self.iterations_spin.setValue(10)
        self.iterations_spin.valueChanged.connect(self.on_iterations_changed)
        params_layout.addWidget(self.iterations_spin, 2, 1)
        
        # Intensity
        params_layout.addWidget(QLabel("Intensity:"), 3, 0)
        self.intensity_slider = QSlider(Qt.Orientation.Horizontal)
        self.intensity_slider.setRange(10, 300)
        self.intensity_slider.setValue(100)
        self.intensity_slider.valueChanged.connect(self.on_intensity_changed)
        params_layout.addWidget(self.intensity_slider, 3, 1)
        
        self.intensity_label = QLabel("1.00")
        params_layout.addWidget(self.intensity_label, 3, 2)
        
        # Blend factor
        params_layout.addWidget(QLabel("Blend Factor:"), 4, 0)
        self.blend_slider = QSlider(Qt.Orientation.Horizontal)
        self.blend_slider.setRange(0, 100)
        self.blend_slider.setValue(50)
        self.blend_slider.valueChanged.connect(self.on_blend_changed)
        params_layout.addWidget(self.blend_slider, 4, 1)
        
        self.blend_label = QLabel("0.50")
        params_layout.addWidget(self.blend_label, 4, 2)
        
        layout.addWidget(params_group)
        
        # NDI controls
        ndi_group = QGroupBox("NDI Streaming")
        ndi_layout = QGridLayout(ndi_group)
        
        ndi_layout.addWidget(QLabel("Input Source:"), 0, 0)
        self.ndi_input_edit = QLineEdit()
        ndi_layout.addWidget(self.ndi_input_edit, 0, 1)
        
        self.ndi_input_btn = QPushButton("Start Input")
        self.ndi_input_btn.clicked.connect(self.toggle_ndi_input)
        ndi_layout.addWidget(self.ndi_input_btn, 0, 2)
        
        ndi_layout.addWidget(QLabel("Output Name:"), 1, 0)
        self.ndi_output_edit = QLineEdit("DeepDream_Stream")
        ndi_layout.addWidget(self.ndi_output_edit, 1, 1)
        
        self.ndi_output_btn = QPushButton("Start Output")
        self.ndi_output_btn.clicked.connect(self.toggle_ndi_output)
        ndi_layout.addWidget(self.ndi_output_btn, 1, 2)
        
        # NDI status
        ndi_status = "📺 NDI: Ready" if self.ndi_handler.ndi_available else "📺 NDI: Install SDK"
        self.ndi_status = QLabel(ndi_status)
        ndi_layout.addWidget(self.ndi_status, 2, 0, 1, 3)
        
        layout.addWidget(ndi_group)
        
        # Action buttons
        self.reset_btn = QPushButton("Reset Dream")
        self.reset_btn.clicked.connect(self.reset_dream)
        layout.addWidget(self.reset_btn)
        
        self.snapshot_btn = QPushButton("Take Snapshot")
        self.snapshot_btn.clicked.connect(self.take_snapshot)
        layout.addWidget(self.snapshot_btn)
        
        return widget
    
    def _create_preview(self) -> QWidget:
        """Create preview panel"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Title
        title = QLabel("DeepDream Stream - GPU Accelerated")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #00ff00;")
        layout.addWidget(title)
        
        # Preview
        self.preview_label = QLabel()
        self.preview_label.setMinimumSize(512, 512)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet("border: 2px solid gray; background-color: black;")
        self.preview_label.setText("Load an image to start")
        layout.addWidget(self.preview_label)
        
        # Status
        self.status_label = QLabel("Ready")
        layout.addWidget(self.status_label)
        
        # GPU status
        gpu_status = f"🚀 GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "💻 CPU Processing"
        self.gpu_label = QLabel(gpu_status)
        self.gpu_label.setStyleSheet("color: #00ff00;" if torch.cuda.is_available() else "color: orange;")
        layout.addWidget(self.gpu_label)
        
        # Performance info
        self.fps_label = QLabel("FPS: --")
        layout.addWidget(self.fps_label)
        
        return widget
    
    @pyqtSlot(np.ndarray)
    def update_preview(self, frame: np.ndarray):
        """Update preview display"""
        try:
            # Resize for preview
            preview_frame = cv2.resize(frame, (512, 512))
            h, w, ch = preview_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(preview_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            pixmap = QPixmap.fromImage(qt_image)
            self.preview_label.setPixmap(pixmap)
            self.current_frame = frame
        except Exception as e:
            logger.error(f"Preview update error: {e}")
    
    @pyqtSlot(float)
    def update_fps(self, fps: float):
        """Update FPS display"""
        self.fps_label.setText(f"FPS: {fps:.1f}")
    
    # Event handlers
    def load_image(self):
        """Load base image"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Image", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if file_path:
            image = cv2.imread(file_path)
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                self.processing_thread.add_input_frame(image)
                self.status_label.setText(f"Loaded: {Path(file_path).name}")
    
    def on_octaves_changed(self, value):
        self.engine.update_parameters(octaves=value)
        self.osc_handler.send_message('/dream/octaves', value)
    
    def on_step_size_changed(self, value):
        self.engine.update_parameters(step_size=value)
        self.osc_handler.send_message('/dream/step_size', value)
    
    def on_iterations_changed(self, value):
        self.engine.update_parameters(iterations=value)
        self.osc_handler.send_message('/dream/iterations', value)
    
    def on_intensity_changed(self, value):
        intensity = value / 100.0
        self.intensity_label.setText(f"{intensity:.2f}")
        self.engine.update_parameters(intensity=intensity)
        self.osc_handler.send_message('/dream/intensity', intensity)
    
    def on_blend_changed(self, value):
        blend = value / 100.0
        self.blend_label.setText(f"{blend:.2f}")
        self.engine.update_parameters(blend_factor=blend)
        self.osc_handler.send_message('/dream/blend_factor', blend)
    
    def toggle_ndi_input(self):
        """Toggle NDI input"""
        if self.ndi_handler.input_enabled:
            self.ndi_handler.stop_input()
            self.ndi_input_btn.setText("Start Input")
            self.ndi_status.setText("📺 NDI Input: Stopped")
        else:
            source = self.ndi_input_edit.text()
            if source and self.ndi_handler.start_input(source):
                self.ndi_input_btn.setText("Stop Input")
                self.ndi_status.setText(f"📺 NDI Input: {source}")
    
    def toggle_ndi_output(self):
        """Toggle NDI output"""
        if self.ndi_handler.output_enabled:
            self.ndi_handler.stop_output()
            self.ndi_output_btn.setText("Start Output")
            self.ndi_status.setText("📺 NDI Output: Stopped")
        else:
            name = self.ndi_output_edit.text()
            if name and self.ndi_handler.start_output(name):
                self.ndi_output_btn.setText("Stop Output")
                self.ndi_status.setText(f"📺 NDI Output: {name}")
    
    def reset_dream(self):
        """Reset DeepDream state"""
        self.engine.reset_state()
        self.status_label.setText("Dream state reset")
    
    def take_snapshot(self):
        """Save current frame"""
        if self.current_frame is not None:
            timestamp = int(time.time())
            filename = f"deepdream_{timestamp}.png"
            save_frame = cv2.cvtColor(self.current_frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(filename, save_frame)
            self.status_label.setText(f"Saved: {filename}")
            logger.info(f"Snapshot saved: {filename}")
    
    # OSC control methods
    def set_intensity(self, value): self.intensity_slider.setValue(int(value * 100))
    def set_octaves(self, value): self.octaves_spin.setValue(value)
    def set_step_size(self, value): self.step_size_spin.setValue(value)
    def set_iterations(self, value): self.iterations_spin.setValue(value)
    def set_blend_factor(self, value): self.blend_slider.setValue(int(value * 100))
    def set_ndi_input(self, value): self.ndi_input_edit.setText(value)
    def set_ndi_output(self, value): self.ndi_output_edit.setText(value)
    
    def _load_config(self) -> dict:
        """Load configuration"""
        try:
            if Path("config.json").exists():
                with open("config.json", 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"Config load error: {e}")
        return {}
    
    def _save_config(self):
        """Save configuration"""
        config = {
            "octaves": self.octaves_spin.value(),
            "step_size": self.step_size_spin.value(),
            "iterations": self.iterations_spin.value(),
            "intensity": self.intensity_slider.value() / 100.0,
            "blend_factor": self.blend_slider.value() / 100.0,
            "ndi_input": self.ndi_input_edit.text(),
            "ndi_output": self.ndi_output_edit.text()
        }
        try:
            with open("config.json", 'w') as f:
                json.dump(config, f, indent=2)
        except Exception as e:
            logger.error(f"Config save error: {e}")
    
    def _apply_config(self):
        """Apply loaded configuration"""
        if self.config:
            self.octaves_spin.setValue(self.config.get("octaves", 3))
            self.step_size_spin.setValue(self.config.get("step_size", 0.01))
            self.iterations_spin.setValue(self.config.get("iterations", 10))
            self.intensity_slider.setValue(int(self.config.get("intensity", 1.0) * 100))
            self.blend_slider.setValue(int(self.config.get("blend_factor", 0.5) * 100))
            self.ndi_input_edit.setText(self.config.get("ndi_input", ""))
            self.ndi_output_edit.setText(self.config.get("ndi_output", "DeepDream_Stream"))
    
    def closeEvent(self, event):
        """Clean shutdown"""
        logger.info("Shutting down DeepDream Stream...")
        self.processing_thread.stop()
        self.processing_thread.wait()
        self.ndi_handler.stop_input()
        self.ndi_handler.stop_output()
        self._save_config()
        event.accept()


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setApplicationName("DeepDream Stream - GPU")
    
    window = DeepDreamGUI()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
