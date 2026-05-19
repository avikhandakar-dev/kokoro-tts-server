# whisper_server.py
# Whisper ASR server for speech-to-text transcription

import torch
import numpy as np
import librosa
import os
import logging
import asyncio
import io
from typing import Optional, List, Dict, Any

# Import Whisper for transcription
try:
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

# Setup logging
logger = logging.getLogger(__name__)

class WhisperTranscriptionServer:
    def __init__(self, model_path="whisper", device="auto"):
        self.model_path = model_path
        self.device = self._get_device(device)
        self.model = None
        self.processor = None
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
        """Load the Whisper model from local files"""
        logger.info(f"Loading Whisper model from local path: {self.model_path}")
        
        if not WHISPER_AVAILABLE:
            raise ImportError("Whisper dependencies not available. Install with: pip install transformers librosa")
        
        try:
            # Check if local model files exist
            model_file = os.path.join(self.model_path, "pytorch_model.bin")
            config_file = os.path.join(self.model_path, "config.json")
            
            if os.path.exists(model_file) and os.path.exists(config_file):
                logger.info(f"Found local Whisper model files:")
                logger.info(f"  Model: {model_file}")
                logger.info(f"  Config: {config_file}")
                
                # Load processor and model from local path
                self.processor = WhisperProcessor.from_pretrained(self.model_path)
                self.model = WhisperForConditionalGeneration.from_pretrained(self.model_path)
                
                # Move model to device
                self.model = self.model.to(self.device)
                self.model.eval()
                
                logger.info(f"Whisper model loaded successfully on {self.device}!")
            else:
                logger.warning(f"Local Whisper model files not found at {self.model_path}")
                logger.info("Falling back to downloading model from HuggingFace...")
                # Fallback to downloading from HF
                self.processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
                self.model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
                self.model = self.model.to(self.device)
                self.model.eval()
                logger.info("Whisper model loaded successfully (downloaded)!")
            
        except Exception as e:
            logger.error(f"Error loading Whisper model: {e}")
            raise
    
    def load_audio(self, audio_data: bytes) -> np.ndarray:
        """Load audio from bytes and convert to the format expected by Whisper"""
        try:
            # Save audio data to temporary file
            temp_audio_path = "/tmp/temp_audio.wav"
            with open(temp_audio_path, "wb") as f:
                f.write(audio_data)
            
            # Load audio using librosa (Whisper expects 16kHz)
            audio, sr = librosa.load(temp_audio_path, sr=16000)
            
            # Clean up temp file
            os.remove(temp_audio_path)
            
            return audio
            
        except Exception as e:
            logger.error(f"Error loading audio: {e}")
            raise
    
    async def transcribe_audio(self, audio_data: bytes, language: str = None, 
                              task: str = "transcribe", return_timestamps: bool = False) -> dict:
        """Transcribe audio using Whisper model"""
        try:
            if not self.model or not self.processor:
                raise RuntimeError("Whisper model not loaded")
            
            # Load and preprocess audio
            audio = self.load_audio(audio_data)
            duration_seconds = len(audio) / 16000  # 16kHz sample rate
            
            # Prepare inputs
            inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
            input_features = inputs.input_features.to(self.device)
            
            # Set up generation parameters
            forced_decoder_ids = None
            if language:
                # Map language codes to Whisper language tokens
                lang_token = f"<|{language}|>"
                task_token = f"<|{task}|>"
                
                # Get token IDs
                lang_id = self.processor.tokenizer.convert_tokens_to_ids(lang_token)
                task_id = self.processor.tokenizer.convert_tokens_to_ids(task_token)
                
                if lang_id != self.processor.tokenizer.unk_token_id:
                    forced_decoder_ids = [
                        [1, lang_id],
                        [2, task_id]
                    ]
            
            # Generate transcription
            with torch.no_grad():
                if return_timestamps:
                    # Generate with timestamps
                    predicted_ids = self.model.generate(
                        input_features,
                        forced_decoder_ids=forced_decoder_ids,
                        return_timestamps=True
                    )
                else:
                    # Generate without timestamps
                    predicted_ids = self.model.generate(
                        input_features,
                        forced_decoder_ids=forced_decoder_ids
                    )
            
            # Decode the transcription
            transcription = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            
            # Extract detected language if not specified
            detected_language = None
            if not language:
                # Try to detect language from the generated tokens
                first_tokens = predicted_ids[0][:5].tolist()
                for token_id in first_tokens:
                    token = self.processor.tokenizer.decode([token_id])
                    if token.startswith('<|') and token.endswith('|>') and len(token) == 5:
                        detected_language = token[2:-2]
                        break
            
            # Process timestamps if requested
            timestamps = None
            if return_timestamps:
                # This is a simplified timestamp extraction
                # In practice, you'd need more sophisticated timestamp processing
                timestamps = [{"start": 0.0, "end": duration_seconds, "text": transcription}]
            
            return {
                "text": transcription.strip(),
                "language": language or detected_language,
                "task": task,
                "duration_seconds": duration_seconds,
                "timestamps": timestamps,
                "status": "Transcription completed successfully"
            }
            
        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            return {
                "text": "",
                "language": language,
                "task": task,
                "error": str(e),
                "status": f"Error: {str(e)}"
            }

# Global whisper server instance
whisper_server = None
whisper_lock = asyncio.Lock()

async def initialize_whisper_server():
    """Initialize the Whisper server"""
    global whisper_server
    try:
        whisper_server = WhisperTranscriptionServer()
        logger.info("Whisper transcription server initialized successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize Whisper server: {e}")
        whisper_server = None
        return False

def get_whisper_server():
    """Get the global whisper server instance"""
    return whisper_server

def is_whisper_available():
    """Check if Whisper dependencies are available"""
    return WHISPER_AVAILABLE

def is_whisper_loaded():
    """Check if Whisper server is loaded and ready"""
    return whisper_server is not None and whisper_server.model is not None