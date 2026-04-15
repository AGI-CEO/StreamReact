import asyncio
import json
import logging
import sys
from enum import Enum
from typing import Optional
from pydantic import BaseModel
from google import genai
import google.genai.types as types
from src.config import Settings, settings

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class EmotionLabel(str, Enum):
    JOKE = "joke"
    HYPE = "hype"
    RAGE = "rage"
    CRINGE = "cringe"
    WHOLESOME = "wholesome"
    SARCASTIC = "sarcastic"
    SHOCKED = "shocked"
    SUS = "sus"
    SAD = "sad"
    NEUTRAL = "neutral"

class ClassificationResult(BaseModel):
    emotion: EmotionLabel
    transcript: str     # original text that was classified
    
def keyword_match(text: str, settings: Settings) -> Optional[EmotionLabel]:
    """
    0-ms latency local heuristic scan for emotional keywords.
    Returns the EmotionLabel if found, otherwise None.
    """
    if not text or len(text.strip()) < 3:
        return None
        
    text_lower = text.lower()
    
    # Iterate through emotion keywords in settings
    for emotion_key, keywords in settings.emotion_keywords.items():
        for kw in keywords:
            if kw in text_lower:
                logger.info(f"Keyword '{kw}' triggered emotion: {emotion_key}")
                try:
                    return EmotionLabel(emotion_key)
                except ValueError:
                    pass
                    
    return None

class SFXPromptOutput(BaseModel):
    sfx_prompt: str

SFX_PROMPT_SYSTEM = """
You are an expert sound designer generating prompts for ElevenLabs Sound Effects API.
Given a raw transcript and an emotion, generate a 3-8 word descriptive sound effect prompt.
Do not include speech, only non-vocal sounds, Foley, musical stings, or environmental elements.
Return JSON matching the schema.
"""

async def generate_sfx_prompt(transcript: str, emotion: str, settings: Settings) -> str:
    """
    Called during the Self-Improvement loop to autonomously generate a new SFX prompt
    for an otherwise unseen transcript context.
    """
    try:
        client = genai.Client(api_key=settings.google_ai_api_key)
        
        prompt = f"Transcript: '{transcript}'\nEmotion: {emotion}\nGenerate the sfx_prompt."

        response = await client.aio.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=SFXPromptOutput,
                temperature=0.7,
                system_instruction=SFX_PROMPT_SYSTEM
            )
        )
        
        response_text = response.text
        if response_text:
            data = json.loads(response_text)
            return data.get("sfx_prompt", f"{emotion.lower()} sound effect")
            
        return f"{emotion.lower()} sound effect"
        
    except Exception as e:
        logger.error(f"Error generating SFX prompt: {str(e)}")
        return f"{emotion.lower()} sound effect"

if __name__ == "__main__":
    async def main():
        if len(sys.argv) < 2:
            print('Usage: python -m src.classifier "The text to classify"')
            return

        transcript = sys.argv[1]
        emotion = keyword_match(transcript, settings)
        if emotion:
            print(f"Keyword match: {emotion}")
            sfx = await generate_sfx_prompt(transcript, emotion.value, settings)
            print(f"Generated SFX prompt: {sfx}")
        else:
            print("No keyword match.")

    asyncio.run(main())
