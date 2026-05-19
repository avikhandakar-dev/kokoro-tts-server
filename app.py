# app.py
# Main FastAPI application combining Kokoro TTS and Whisper ASR services

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
import torch
import base64
import time
import os
import logging
import uvicorn
import requests
from typing import List, Optional, Dict, Any

# Import our service modules
from kokoro_tts import (
    initialize_kokoro_server, 
    get_kokoro_server, 
    is_kokoro_available, 
    is_kokoro_loaded,
    kokoro_lock
)
from whisper_server import (
    initialize_whisper_server, 
    get_whisper_server, 
    is_whisper_available, 
    is_whisper_loaded,
    whisper_lock
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Kokoro TTS + Whisper ASR API Server",
    description="Combined API server for text-to-speech (Kokoro) and speech-to-text (Whisper)",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
server_start_time = time.time()

# Pydantic models for request/response validation
class GenerateRequest(BaseModel):
    prompt: str
    max_length: Optional[int] = 512
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 50

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = []

class GenerateResponse(BaseModel):
    response: str
    model: str
    prompt: str

class ChatResponse(BaseModel):
    response: str
    message: str
    model: str

class TTSRequest(BaseModel):
    text: str
    voice: Optional[str] = "af_heart"  # Default voice
    lang_code: Optional[str] = "a"     # Default language

class TTSResponse(BaseModel):
    text: str
    voice: str
    lang_code: str
    status: str
    model: str
    audio_data: Optional[str] = None  # Base64 encoded audio
    sample_rate: Optional[int] = None
    duration_ms: Optional[float] = None
    error: Optional[str] = None

class TranscribeRequest(BaseModel):
    language: Optional[str] = None  # Auto-detect if None
    task: Optional[str] = "transcribe"  # "transcribe" or "translate"
    return_timestamps: Optional[bool] = False

class TranscribeResponse(BaseModel):
    text: str
    language: Optional[str] = None
    task: str
    model: str
    duration_seconds: Optional[float] = None
    timestamps: Optional[List[Dict[str, Any]]] = None
    error: Optional[str] = None
    status: str

class HealthResponse(BaseModel):
    status: str
    models: Dict[str, Any]
    device: str
    uptime: float
    services: Dict[str, bool]

# Initialize services on startup
@app.on_event("startup")
async def startup_event():
    """Initialize both TTS and ASR services on startup"""
    logger.info("🚀 Starting combined TTS + ASR server...")
    
    # Initialize Kokoro TTS
    kokoro_success = await initialize_kokoro_server()
    if kokoro_success:
        logger.info("✅ Kokoro TTS service ready")
    else:
        logger.warning("⚠️ Kokoro TTS service failed to initialize")
    
    # Initialize Whisper ASR
    whisper_success = await initialize_whisper_server()
    if whisper_success:
        logger.info("✅ Whisper ASR service ready")
    else:
        logger.warning("⚠️ Whisper ASR service failed to initialize")
    
    if not kokoro_success and not whisper_success:
        logger.error("❌ Both services failed to initialize!")
    else:
        logger.info("🎉 Server initialization complete!")

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint for both services"""
    kokoro_healthy = is_kokoro_loaded()
    whisper_healthy = is_whisper_loaded()
    
    overall_status = "healthy" if (kokoro_healthy or whisper_healthy) else "unhealthy"
    uptime = time.time() - server_start_time
    
    kokoro_server = get_kokoro_server()
    whisper_server = get_whisper_server()
    
    return HealthResponse(
        status=overall_status,
        models={
            "tts": {
                "name": "hexgrad/Kokoro-82M",
                "loaded": kokoro_healthy,
                "available": is_kokoro_available()
            },
            "asr": {
                "name": "openai/whisper-tiny", 
                "loaded": whisper_healthy,
                "available": is_whisper_available()
            }
        },
        device=kokoro_server.device if kokoro_server else "unknown",
        uptime=uptime,
        services={
            "kokoro_available": is_kokoro_available(),
            "whisper_available": is_whisper_available(),
            "kokoro_loaded": kokoro_healthy,
            "whisper_loaded": whisper_healthy
        }
    )

# =============================================================================
# TTS ENDPOINTS (Kokoro)
# =============================================================================

@app.post("/tts", response_model=TTSResponse)
async def text_to_speech(request: TTSRequest):
    """Text-to-Speech endpoint using Kokoro"""
    if not is_kokoro_loaded():
        raise HTTPException(status_code=503, detail="Kokoro TTS model not loaded")
    
    try:
        kokoro_server = get_kokoro_server()
        async with kokoro_lock:
            result = await kokoro_server.generate_speech(
                text=request.text,
                voice=request.voice,
                lang_code=request.lang_code
            )
        
        return TTSResponse(
            text=result["text"],
            voice=result["voice"],
            lang_code=result["lang_code"],
            status=result["status"],
            model="hexgrad/Kokoro-82M",
            audio_data=result.get("audio_data"),
            sample_rate=result.get("sample_rate"),
            duration_ms=result.get("duration_ms"),
            error=result.get("error")
        )
        
    except Exception as e:
        logger.error(f"Error in TTS endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/tts/audio")
async def text_to_speech_audio(request: TTSRequest):
    """Text-to-Speech endpoint that returns audio file directly"""
    if not is_kokoro_loaded():
        raise HTTPException(status_code=503, detail="Kokoro TTS model not loaded")
    
    try:
        kokoro_server = get_kokoro_server()
        async with kokoro_lock:
            result = await kokoro_server.generate_speech(
                text=request.text,
                voice=request.voice,
                lang_code=request.lang_code
            )
        
        if "error" in result:
            raise HTTPException(status_code=500, detail=result["error"])
        
        # Decode base64 audio data
        audio_bytes = base64.b64decode(result["audio_data"])
        
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f"attachment; filename=tts_output.wav",
                "X-Sample-Rate": str(result.get("sample_rate", 24000)),
                "X-Duration-MS": str(result.get("duration_ms", 0)),
                "X-Voice": result.get("voice", "unknown"),
                "X-Lang-Code": result.get("lang_code", "unknown")
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in TTS audio endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# ASR ENDPOINTS (Whisper)
# =============================================================================

@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_audio(
    audio_file: UploadFile = File(...),
    language: Optional[str] = None,
    task: str = "transcribe",
    return_timestamps: bool = False
):
    """Transcribe audio file to text using Whisper"""
    if not is_whisper_loaded():
        raise HTTPException(status_code=503, detail="Whisper ASR model not loaded")
    
    # Validate file type
    if not audio_file.content_type or not audio_file.content_type.startswith('audio/'):
        raise HTTPException(status_code=400, detail="File must be an audio file")
    
    try:
        # Read audio file
        audio_data = await audio_file.read()
        
        # Transcribe audio
        whisper_server = get_whisper_server()
        async with whisper_lock:
            result = await whisper_server.transcribe_audio(
                audio_data=audio_data,
                language=language,
                task=task,
                return_timestamps=return_timestamps
            )
        
        return TranscribeResponse(
            text=result["text"],
            language=result["language"],
            task=result["task"],
            model="openai/whisper-tiny",
            duration_seconds=result.get("duration_seconds"),
            timestamps=result.get("timestamps"),
            error=result.get("error"),
            status=result.get("status", "completed")
        )
        
    except Exception as e:
        logger.error(f"Error in transcribe endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe/url", response_model=TranscribeResponse)
async def transcribe_audio_url(request: dict):
    """Transcribe audio from URL using Whisper"""
    if not is_whisper_loaded():
        raise HTTPException(status_code=503, detail="Whisper ASR model not loaded")
    
    url = request.get("url")
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")
    
    try:
        # Download audio from URL
        response = requests.get(url)
        response.raise_for_status()
        
        # Transcribe audio
        whisper_server = get_whisper_server()
        async with whisper_lock:
            result = await whisper_server.transcribe_audio(
                audio_data=response.content,
                language=request.get("language"),
                task=request.get("task", "transcribe"),
                return_timestamps=request.get("return_timestamps", False)
            )
        
        return TranscribeResponse(
            text=result["text"],
            language=result["language"],
            task=result["task"],
            model="openai/whisper-tiny",
            duration_seconds=result.get("duration_seconds"),
            timestamps=result.get("timestamps"),
            error=result.get("error"),
            status=result.get("status", "completed")
        )
        
    except Exception as e:
        logger.error(f"Error in transcribe URL endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# UTILITY ENDPOINTS
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Kokoro TTS + Whisper ASR API Server",
        "services": {
            "tts": {
                "model": "hexgrad/Kokoro-82M",
                "available": is_kokoro_available(),
                "loaded": is_kokoro_loaded()
            },
            "asr": {
                "model": "openai/whisper-tiny",
                "available": is_whisper_available(), 
                "loaded": is_whisper_loaded()
            }
        },
        "endpoints": {
            "tts": ["/tts", "/tts/audio", "/generate", "/chat"],
            "asr": ["/transcribe", "/transcribe/url"]
        },
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/info")
async def model_info():
    """Get detailed model information"""
    kokoro_server = get_kokoro_server()
    whisper_server = get_whisper_server()
    
    # Kokoro model information
    kokoro_local_exists = os.path.exists("hexgrad/Kokoro-82M/kokoro-v1_0.pth")
    
    # Whisper model information  
    whisper_local_exists = os.path.exists("whisper/pytorch_model.bin")
    
    return {
        "models": {
            "tts": {
                "name": "hexgrad/Kokoro-82M",
                "type": "Text-to-Speech (TTS)",
                "device": kokoro_server.device if kokoro_server else "unknown",
                "parameters": "82M",
                "framework": "Kokoro (StyleTTS2 + ISTFTNet)",
                "available": is_kokoro_available(),
                "loaded": is_kokoro_loaded(),
                "sample_rate": 24000,
                "default_voice": "af_heart",
                "default_lang": "a",
                "local_model_path": "hexgrad/Kokoro-82M",
                "local_model_exists": kokoro_local_exists
            },
            "asr": {
                "name": "openai/whisper-tiny",
                "type": "Automatic Speech Recognition (ASR)",
                "device": whisper_server.device if whisper_server else "unknown",
                "parameters": "39M",
                "framework": "Whisper (Transformer)",
                "available": is_whisper_available(),
                "loaded": is_whisper_loaded(),
                "sample_rate": 16000,
                "local_model_path": "whisper",
                "local_model_exists": whisper_local_exists,
                "supported_languages": ["en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"]
            }
        },
        "system": {
            "torch_version": torch.__version__,
            "device_info": {
                "cuda_available": torch.cuda.is_available(),
                "mps_available": torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False
            },
            "env_vars": {
                "KOKORO_MODEL_PATH": os.environ.get("KOKORO_MODEL_PATH"),
                "HF_HOME": os.environ.get("HF_HOME")
            }
        }
    }

@app.get("/voices")
async def list_voices():
    """List available TTS voices"""
    # Common Kokoro voices based on documentation
    voices = [
        "af_heart", "af_sky", "af_bella", "af_sarah", "af_nicole",
        "am_adam", "am_michael", "bf_emma", "bf_isabella", "bm_george"
    ]
    
    return {
        "voices": voices,
        "default": "af_heart",
        "note": "Voice availability may depend on language code"
    }

@app.get("/languages")
async def list_languages():
    """List available language codes for TTS"""
    languages = {
        "a": "English (American)",
        "b": "English (British)", 
        "c": "Chinese",
        "j": "Japanese",
        "k": "Korean"
    }
    
    return {
        "languages": languages,
        "default": "a",
        "note": "Language support may vary"
    }

if __name__ == '__main__':
    print(f"🚀 Starting Combined TTS + ASR FastAPI server...")
    print(f"🎤 TTS Model: hexgrad/Kokoro-82M")
    print(f"🎧 ASR Model: openai/whisper-tiny")
    print(f"📦 Kokoro available: {is_kokoro_available()}")
    print(f"📦 Whisper available: {is_whisper_available()}")
    print(f"🌐 Server will be available at: http://localhost:8080")
    print(f"📚 API Documentation: http://localhost:8080/docs")
    print(f"🔍 Interactive API: http://localhost:8080/redoc")
    print(f"")
    print(f"🎵 TTS Endpoints:")
    print(f"   POST /tts - Text to speech (JSON response)")
    print(f"   POST /tts/audio - Text to speech (WAV file)")
    print(f"🎧 ASR Endpoints:")
    print(f"   POST /transcribe - Audio file to text")
    print(f"   POST /transcribe/url - Audio URL to text")
    print(f"")
    
    if not is_kokoro_available():
        print(f"⚠️  WARNING: Kokoro library not installed!")
        print(f"   Install with: pip install kokoro>=0.9.2 soundfile")
    
    if not is_whisper_available():
        print(f"⚠️  WARNING: Whisper dependencies not installed!")
        print(f"   Install with: pip install transformers librosa")
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
        log_level="info"
    )