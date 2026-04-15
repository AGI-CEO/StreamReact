import asyncio
import logging
import queue
import sys
import threading
from datetime import datetime
from typing import Optional

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from pydantic import BaseModel

from src.config import Settings, settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TranscriptionResult(BaseModel):
    text: str
    timestamp: datetime
    duration_seconds: float
    language: str = "en"

class TranscriptionPipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        # Load the faster-whisper WhisperModel
        self.model = WhisperModel(settings.whisper_model, compute_type="int8")
        self.output_queue = queue.Queue()
        self.processing_queue = queue.Queue()
        
        # Audio parameters
        self.sample_rate = 16000
        self.channels = 1
        
        # Dynamic VAD buffering logic
        self.min_chunk_duration = 0.4     # min seconds before a cut can happen
        self.max_chunk_duration = 5.0     # absolute max seconds before forced flush
        self.silence_duration = 0.2       # seconds of trailing silence to flush
        self.silence_threshold = 300.0    # RMS int16 amplitude to be considered speech
        
        self.audio_buffer = []
        self.silence_frames = 0
        self.stream = None
        self._stop_event = threading.Event()
        self._processing_thread = None

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback for sounddevice.InputStream"""
        if status:
            logger.warning(f"Audio callback status: {status}")
        
        self.audio_buffer.append(indata.copy())
        
        # Calculate approximate volume
        rms = np.sqrt(np.mean(indata.astype(np.float32)**2))
        if rms < self.silence_threshold:
            self.silence_frames += frames
        else:
            self.silence_frames = 0
            
        total_samples = sum(len(b) for b in self.audio_buffer)
        duration = total_samples / self.sample_rate
        silence_sec = self.silence_frames / self.sample_rate
        
        # Flush if we have at least min duration AND silence has occurred
        # OR if we hit absolute max duration to prevent endless buffering
        flush_silence = duration >= self.min_chunk_duration and silence_sec >= self.silence_duration
        flush_max = duration >= self.max_chunk_duration
        
        if flush_silence or flush_max:
            chunk = np.concatenate(self.audio_buffer, axis=0)
            self.processing_queue.put((chunk, duration))
            self.audio_buffer = []
            self.silence_frames = 0

    def _processing_loop(self):
        """Background thread for processing audio chunks"""
        while not self._stop_event.is_set():
            try:
                # Use a timeout to allow checking stop_event
                audio_np, duration = self.processing_queue.get(timeout=1.0)
                result = self._process_audio(audio_np, duration)
                if result:
                    self.output_queue.put(result)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in processing loop: {e}")

    def _process_audio(self, audio_np: np.ndarray, duration: float) -> Optional[TranscriptionResult]:
        """Normalize and transcribe audio chunk"""
        # Normalize int16 -> float32 (divide by 32768.0)
        if audio_np.dtype == np.int16:
            audio_float = audio_np.astype(np.float32) / 32768.0
        else:
            audio_float = audio_np.astype(np.float32)

        # Ensure it's mono (squeeze if necessary)
        if len(audio_float.shape) > 1:
            audio_float = audio_float.squeeze()

        # Run transcription with VAD filter
        segments, info = self.model.transcribe(audio_float, language="en", vad_filter=True)
        
        # Concatenate all segment texts
        text_parts = [segment.text.strip() for segment in segments]
        full_text = " ".join(text_parts).strip()
        
        # If result text is empty or less than 5 chars, return None
        if len(full_text) < 5:
            return None
            
        return TranscriptionResult(
            text=full_text,
            timestamp=datetime.now(),
            duration_seconds=duration,
            language=info.language
        )

    async def start(self):
        """Start the STT pipeline"""
        self._stop_event.clear()
        self._processing_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._processing_thread.start()
        
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype='int16',
            device=self.settings.audio_device_index,
            callback=self._audio_callback
        )
        self.stream.start()
        dev_name = "default mic" if self.settings.audio_device_index is None else f"mic {self.settings.audio_device_index}"
        logger.info(f"STT pipeline started, listening on {dev_name}")

    async def stop(self):
        """Stop the STT pipeline"""
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        
        self._stop_event.set()
        if self._processing_thread:
            self._processing_thread.join()
            self._processing_thread = None
            
        logger.info("STT pipeline stopped")

    async def get_transcription(self) -> TranscriptionResult:
        """Async wrapper to get next transcription from queue"""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.output_queue.get)

if __name__ == "__main__":
    print("STT module loaded successfully")
    if "--list-mics" in sys.argv:
        print("\n--- Available Input Devices ---")
        devices = sd.query_devices()
        default_idx = sd.default.device[0]
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                is_default = " (DEFAULT)" if i == default_idx else ""
                print(f"[{i}] {dev['name']}{is_default}")
        print("\nTo use a specific mic, set AUDIO_DEVICE_INDEX in .env\n")
        sys.exit(0)
    
    if "--test" in sys.argv:
        async def run_test():
            pipeline = TranscriptionPipeline(settings)
            print("Recording 3 seconds of audio...")
            
            # For testing, we can manually capture and process
            # or just run the pipeline for a few seconds.
            await pipeline.start()
            try:
                # Wait a bit longer to ensure we get a chunk (chunk_duration is 2s)
                await asyncio.sleep(4)
                print("Retrieving transcription...")
                try:
                    # Use wait_for to not block forever if no speech detected
                    result = await asyncio.wait_for(pipeline.get_transcription(), timeout=5)
                    print(f"Transcription: {result.text}")
                except asyncio.TimeoutError:
                    print("No speech detected or transcription timed out.")
            finally:
                await pipeline.stop()

        asyncio.run(run_test())
