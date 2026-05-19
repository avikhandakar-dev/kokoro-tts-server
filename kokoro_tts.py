# kokoro_tts.py
# Kokoro TTS server for text-to-speech generation

import torch
import json
import numpy as np
import io
import base64
import asyncio
import time
import os
import logging
import soundfile as sf
import site
from typing import List, Optional, Dict, Any

# Import official Kokoro library
try:
    from kokoro import KPipeline
    KOKORO_AVAILABLE = True
except ImportError:
    KOKORO_AVAILABLE = False

# Setup logging
logger = logging.getLogger(__name__)

class KokoroTTSServer:
    def __init__(self, model_path="hexgrad/Kokoro-82M", device="auto"):
        self.model_path = model_path
        self.device = self._get_device(device)
        self.pipeline = None
        self.load_model()
    
    def _get_device(self, device):
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():  # Apple M1/M2
                return "mps"
            else:
                return "cpu"
        return device
    
    def load_model(self):
        """Load the Kokoro-82M TTS model using official library with local model"""
        logger.info(f"Loading Kokoro-82M TTS model from local path: {self.model_path}")
        
        if not KOKORO_AVAILABLE:
            raise ImportError("Kokoro library not available. Install with: pip install kokoro>=0.9.2 soundfile")
        
        try:
            # Check if local model files exist
            model_file = os.path.join(self.model_path, "kokoro-v1_0.pth")
            config_file = os.path.join(self.model_path, "config.json")
            
            if os.path.exists(model_file) and os.path.exists(config_file):
                logger.info(f"Found local model files:")
                logger.info(f"  Model: {model_file}")
                logger.info(f"  Config: {config_file}")
                
                # Set environment variable to point to local model
                # This is a common pattern for ML libraries
                os.environ['KOKORO_MODEL_PATH'] = os.path.abspath(self.model_path)
                os.environ['HF_HOME'] = os.path.abspath(os.path.dirname(self.model_path))
                
                # Try different approaches to load local model
                methods_tried = []
                
                try:
                    # Method 1: Try with model_id as local path (common HF pattern)
                    abs_path = os.path.abspath(self.model_path)
                    self.pipeline = KPipeline(lang_code='a', model_id=abs_path)
                    logger.info("Kokoro TTS pipeline loaded successfully from local model (model_id)!")
                except (TypeError, AttributeError) as e:
                    methods_tried.append(f"model_id: {e}")
                    try:
                        # Method 2: Try with model_path parameter
                        self.pipeline = KPipeline(lang_code='a', model_path=self.model_path)
                        logger.info("Kokoro TTS pipeline loaded successfully from local model (model_path)!")
                    except (TypeError, AttributeError) as e:
                        methods_tried.append(f"model_path: {e}")
                        try:
                            # Method 3: Try with model parameter
                            self.pipeline = KPipeline(lang_code='a', model=self.model_path)
                            logger.info("Kokoro TTS pipeline loaded successfully from local model (model)!")
                        except (TypeError, AttributeError) as e:
                            methods_tried.append(f"model: {e}")
                            try:
                                # Method 4: Try passing local path as first positional arg
                                self.pipeline = KPipeline(self.model_path, lang_code='a')
                                logger.info("Kokoro TTS pipeline loaded successfully from local model (positional)!")
                            except (TypeError, AttributeError) as e:
                                methods_tried.append(f"positional: {e}")
                                # Method 5: Default loading (may use symlink if created)
                                logger.info("Trying default loading (may use local model via symlink)...")
                                logger.debug(f"Methods tried: {methods_tried}")
                                self.pipeline = KPipeline(lang_code='a')
                                logger.info("Kokoro TTS pipeline loaded (default - check /info to see if local model was used)!")
            else:
                logger.warning(f"Local model files not found at {self.model_path}")
                logger.info("Falling back to downloading model from HuggingFace...")
                # Fallback to default behavior (download from HF)
                self.pipeline = KPipeline(lang_code='a')
                logger.info("Kokoro TTS pipeline loaded successfully (downloaded)!")
            
        except Exception as e:
            logger.error(f"Error loading Kokoro pipeline: {e}")
            # Try fallback without local path
            try:
                logger.info("Attempting fallback to default model loading...")
                self.pipeline = KPipeline(lang_code='a')
                logger.info("Kokoro TTS pipeline loaded successfully (fallback)!")
            except Exception as fallback_error:
                logger.error(f"Fallback also failed: {fallback_error}")
                raise
    
    def text_to_phonemes(self, text: str) -> List[str]:
        """Convert text to phonemes using the vocab mapping"""
        # Enhanced phoneme conversion
        phonemes = []
        text = text.lower().strip()
        
        # Simple character-to-phoneme mapping
        for char in text:
            if char.isalpha() or char == ' ':
                phonemes.append(char)
        
        return phonemes
    
    async def generate_speech(self, text: str, voice: str = "af_heart", lang_code: str = "a") -> dict:
        """Generate speech from text using Kokoro-82M TTS"""
        try:
            if not self.pipeline:
                raise RuntimeError("Kokoro pipeline not loaded")
            
            # Reinitialize pipeline if language changed
            if hasattr(self.pipeline, 'lang_code') and self.pipeline.lang_code != lang_code:
                self.pipeline = KPipeline(lang_code=lang_code)
            
            # Generate audio using the pipeline
            generator = self.pipeline(text, voice=voice)
            
            # Get the first (and typically only) audio output
            audio_data = None
            sample_rate = 24000  # Kokoro default sample rate
            
            for i, (gs, ps, audio) in enumerate(generator):
                logger.info(f"Generated segment {i}: {gs}, {ps}")
                if i == 0:  # Take the first segment
                    audio_data = audio
                    break
            
            if audio_data is None:
                raise RuntimeError("No audio generated")
            
            # Convert audio to base64 for transmission
            audio_buffer = io.BytesIO()
            sf.write(audio_buffer, audio_data, sample_rate, format='WAV')
            audio_buffer.seek(0)
            audio_base64 = base64.b64encode(audio_buffer.read()).decode('utf-8')
            
            duration_ms = len(audio_data) / sample_rate * 1000
            
            return {
                "text": text,
                "voice": voice,
                "lang_code": lang_code,
                "status": "Audio generated successfully",
                "audio_data": audio_base64,
                "sample_rate": sample_rate,
                "duration_ms": duration_ms
            }
            
        except Exception as e:
            logger.error(f"Error generating speech: {e}")
            return {
                "text": text,
                "voice": voice,
                "lang_code": lang_code,
                "status": f"Error: {str(e)}",
                "error": str(e)
            }

def setup_local_model_symlink(local_model_path):
    """Create a symlink to use local model with kokoro library"""
    try:
        # Find where kokoro would cache models
        cache_dirs = [
            os.path.expanduser("~/.cache/huggingface/hub"),
            os.path.expanduser("~/.cache/kokoro"),
            os.path.join(site.getsitepackages()[0], "kokoro", "models")
        ]
        
        model_name = "models--hexgrad--Kokoro-82M"
        
        for cache_dir in cache_dirs:
            if os.path.exists(cache_dir):
                target_dir = os.path.join(cache_dir, model_name)
                
                # Remove existing directory/symlink if it exists
                if os.path.exists(target_dir) or os.path.islink(target_dir):
                    if os.path.islink(target_dir):
                        os.unlink(target_dir)
                    else:
                        logger.info(f"Model already exists at {target_dir}, skipping symlink")
                        continue
                
                # Create symlink
                try:
                    os.makedirs(os.path.dirname(target_dir), exist_ok=True)
                    os.symlink(os.path.abspath(local_model_path), target_dir)
                    logger.info(f"Created symlink: {target_dir} -> {local_model_path}")
                    return True
                except OSError as e:
                    logger.warning(f"Could not create symlink at {target_dir}: {e}")
                    continue
        
        return False
    except Exception as e:
        logger.error(f"Error setting up symlink: {e}")
        return False

# Global kokoro server instance
kokoro_server = None
kokoro_lock = asyncio.Lock()

async def initialize_kokoro_server():
    """Initialize the Kokoro TTS server"""
    global kokoro_server
    try:
        # Try to setup symlink for local model before initializing
        local_model_path = "hexgrad/Kokoro-82M"
        if os.path.exists(local_model_path):
            logger.info("Attempting to setup local model symlink...")
            setup_local_model_symlink(local_model_path)

        kokoro_server = KokoroTTSServer()
        logger.info("Kokoro TTS server initialized successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize Kokoro server: {e}")
        kokoro_server = None
        return False

def get_kokoro_server():
    """Get the global kokoro server instance"""
    return kokoro_server

def is_kokoro_available():
    """Check if Kokoro library is available"""
    return KOKORO_AVAILABLE

def is_kokoro_loaded():
    """Check if Kokoro server is loaded and ready"""
    return kokoro_server is not None and kokoro_server.pipeline is not None