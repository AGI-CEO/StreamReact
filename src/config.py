from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # API Keys
    google_ai_api_key: str
    elevenlabs_api_key: str
    giphy_api_key: str
    turbopuffer_api_key: str

    # Server config
    overlay_http_port: int = 3000
    overlay_ws_port: int = 8765

    # Whisper config
    whisper_model: str = "base"
    audio_device_index: Optional[int] = None

    # Pipeline config
    confidence_threshold: float = 0.7
    vector_distance_threshold: float = 0.35
    sfx_duration: float = 3.0
    reaction_display_duration: float = 4.0
    
    # Heuristic keywords
    emotion_keywords: dict[str, list[str]] = {
        "joke": ["funny", "hilarious", "joke", "lmao", "haha", "rofl", "pun", "laugh"],
        "hype": ["insane", "clutch", "let's go", "lets go", "oh my god", "wow", "epic"],
        "rage": ["broken", "lag", "bullshit", "fuck", "damn it", "stupid game", "trash"],
        "cringe": ["oops", "my bad", "embarrassing", "wrong button", "fail", "cringe"],
        "wholesome": ["thank you", "love you", "appreciate", "support", "best chat", "cute"],
        "shocked": ["jump scare", "scared me", "what the", "jesus", "holy crap", "omg"],
        "sus": ["cheater", "wallhack", "aimbot", "sus", "knew where i was", "cheating"],
        "sarcastic": ["awesome", "favorite", "perfect", "just what i wanted", "slow clap"]
    }

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

settings = Settings()

if __name__ == "__main__":
    print(f"Overlay HTTP Port: {settings.overlay_http_port}")
    print(f"Overlay WS Port: {settings.overlay_ws_port}")
    print(f"Whisper Model: {settings.whisper_model}")
    print(f"Confidence Threshold: {settings.confidence_threshold}")
    print(f"SFX Duration: {settings.sfx_duration}")
    print(f"Reaction Display Duration: {settings.reaction_display_duration}")
