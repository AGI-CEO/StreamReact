import asyncio
import logging
import random
import argparse
from pathlib import Path
from typing import Optional, List
import aiohttp
import aiofiles
from pydantic import BaseModel
from elevenlabs.client import ElevenLabs
from src.config import Settings, settings
from src.blueprints import REACTION_BLUEPRINTS

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Constants
SFX_CACHE_DIR = Path(__file__).parent.parent / "sfx_cache"

class MediaResult(BaseModel):
    gif_url: Optional[str] = None
    sfx_path: Optional[str] = None  # local path to MP3 file
    sfx_url: Optional[str] = None   # HTTP URL for overlay to fetch
    emotion: str
    blueprint_id: str

async def generate_sfx(sfx_prompt: str, duration: float, settings: Settings) -> bytes:
    """Generate sound effects via ElevenLabs API."""
    try:
        client = ElevenLabs(api_key=settings.elevenlabs_api_key)
        # The ElevenLabs sound effects API is not streaming, it returns a generator of bytes
        result = client.text_to_sound_effects.convert(
            text=sfx_prompt,
            duration_seconds=duration,
            prompt_influence=0.4
        )
        audio_bytes = b"".join(result)
        return audio_bytes
    except Exception as e:
        logger.error(f"Error generating SFX: {str(e)}")
        return b""

def get_sfx_cache_path(blueprint_id: str) -> Path:
    """Return the path for a cached SFX file."""
    return SFX_CACHE_DIR / f"{blueprint_id}.mp3"

async def get_cached_sfx(blueprint_id: str, sfx_prompt: str, settings: Settings) -> Optional[Path]:
    """Get a cached SFX file or generate it if it doesn't exist."""
    cache_path = get_sfx_cache_path(blueprint_id)
    if cache_path.exists():
        logger.info(f"SFX Cache Hit: {blueprint_id}")
        return cache_path

    logger.info(f"SFX Cache Miss: {blueprint_id}. Generating...")
    audio_bytes = await generate_sfx(sfx_prompt, settings.sfx_duration, settings)
    
    if audio_bytes:
        SFX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(cache_path, mode='wb') as f:
            await f.write(audio_bytes)
        logger.info(f"SFX cached at: {cache_path}")
        return cache_path
    
    return None

async def precache_all_sfx(settings: Settings) -> int:
    """Pre-generate SFX for all blueprints to eliminate live latency."""
    SFX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    total = len(REACTION_BLUEPRINTS)
    
    for i, blueprint in enumerate(REACTION_BLUEPRINTS, 1):
        cache_path = get_sfx_cache_path(blueprint.id)
        if cache_path.exists():
            continue
            
        logger.info(f"Caching {i}/{total}: {blueprint.id} - {blueprint.sfx_prompt}")
        audio_bytes = await generate_sfx(blueprint.sfx_prompt, settings.sfx_duration, settings)
        
        if audio_bytes:
            async with aiofiles.open(cache_path, mode='wb') as f:
                await f.write(audio_bytes)
            count += 1
            # Add a delay between API calls to avoid rate limiting
            await asyncio.sleep(1)
            
    return count

async def get_gif_url(tag: str, settings: Settings, rating: str = "pg-13") -> Optional[str]:
    """Retrieve a random GIF URL from Giphy matching the tag."""
    url = "https://api.giphy.com/v1/gifs/search"
    params = {
        "api_key": settings.giphy_api_key,
        "q": tag,
        "limit": 10,
        "rating": rating
    }
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, params=params) as response:
                if response.status != 200:
                    logger.error(f"Giphy API error: {response.status}")
                    return None
                    
                data = await response.json()
                gifs = data.get("data", [])
                
                if not gifs:
                    logger.warning(f"No GIFs found for tag: {tag}")
                    return None
                    
                gif = random.choice(gifs)
                return gif["images"]["original"]["url"]
    except Exception as e:
        logger.error(f"Error fetching GIF: {str(e)}")
        return None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Media Fetch Module")
    parser.add_argument("--precache", action="store_true", help="Pre-cache all SFX")
    parser.add_argument("--test-gif", type=str, help="Test Giphy GIF retrieval with tag")
    parser.add_argument("--test-sfx", type=str, help="Test ElevenLabs SFX generation with prompt")
    args = parser.parse_args()

    async def main():
        if args.precache:
            count = await precache_all_sfx(settings)
            print(f"Newly cached {count} SFX items.")
        elif args.test_gif:
            gif_url = await get_gif_url(args.test_gif, settings)
            print(f"GIF URL for '{args.test_gif}': {gif_url}")
        elif args.test_sfx:
            audio_bytes = await generate_sfx(args.test_sfx, settings.sfx_duration, settings)
            if audio_bytes:
                test_path = Path("test_sfx.mp3")
                async with aiofiles.open(test_path, mode='wb') as f:
                    await f.write(audio_bytes)
                print(f"SFX generated and saved to {test_path}")
            else:
                print("Failed to generate SFX.")
        else:
            parser.print_help()

    asyncio.run(main())
