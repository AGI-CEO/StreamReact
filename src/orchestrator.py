import asyncio
import logging
import sys
import argparse
import uuid
from typing import Optional

from src.config import Settings, settings
from src.stt import TranscriptionPipeline, TranscriptionResult
from src.classifier import keyword_match, generate_sfx_prompt, EmotionLabel
from src.search import get_blueprint, upsert_new_reaction, SearchResult
from src.blueprints import ReactionBlueprint
from src.media import get_cached_sfx, get_gif_url
from src.overlay_server import start_servers, fire_reaction

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

async def self_improvement_routine(transcript: str, emotion: str, giphy_tag: str, settings: Settings):
    """Generates a new SFX and upserts it to Turbopuffer autonomously."""
    logger.info(f"Self-Improvement: Generating specific ElevenLabs prompt for new '{emotion}' context...")
    sfx_prompt = await generate_sfx_prompt(transcript, emotion, settings)
    
    new_id = f"r_auto_{uuid.uuid4().hex[:6]}"
    blueprint = ReactionBlueprint(
        id=new_id,
        emotion=emotion,
        context=transcript,
        sfx_prompt=sfx_prompt,
        giphy_tag=giphy_tag,
        intensity="medium",
        gaming_genre="any"
    )
    
    logger.info(f"Self-Improvement: Querying ElevenLabs audio generation for '{new_id}'...")
    sfx_path = await get_cached_sfx(blueprint.id, blueprint.sfx_prompt, settings)
    if sfx_path:
        await upsert_new_reaction(blueprint, settings)
        logger.info(f"Self-Improvement Complete! Context '{transcript}' safely stored as {new_id}.")

async def process_transcription(text: str, settings: Settings) -> bool:
    """Run the full heuristic pipeline for a single transcription chunk."""
    try:
        logger.info(f"STT Heard: '{text}'")
        
        # Stage 1: Local Keyword Heuristic Triage (0ms latency!)
        emotion_label: Optional[EmotionLabel] = keyword_match(text, settings)
        if not emotion_label:
            logger.info("Discarded: No heuristic keywords detected.")
            return False

        emotion = emotion_label.value
        logger.info(f"0ms Keyword Match! Proceeding with emotion: {emotion} for text: '{text}'")

        # Stage 2: turbopuffer Semantic Search (~150ms)
        blueprint_result: Optional[SearchResult] = await get_blueprint(emotion, text, settings)
        
        if not blueprint_result:
            logger.warning(f"No blueprint returned from turbopuffer for: {emotion}")
            return False

        blueprint = blueprint_result.blueprint
        dist = blueprint_result.similarity_score
        
        gif_task = asyncio.create_task(get_gif_url(blueprint.giphy_tag or emotion, settings))

        # Stage 3: Routing based on Semantic Distance Threshold
        if dist < settings.vector_distance_threshold:
            # Cache HIT!
            logger.info(f"Hit! Reusing {blueprint.id} Context match ($dist={dist:.2f})")
            sfx_task = asyncio.create_task(get_cached_sfx(blueprint.id, blueprint.sfx_prompt, settings))
            
            gif_url, sfx_path = await asyncio.gather(gif_task, sfx_task)
            
            if sfx_path:
                await fire_reaction(
                    gif_url, sfx_path.name, settings.reaction_display_duration, emotion, settings
                )
        else:
            # Cache MISS! New unfamiliar context detected!
            logger.info(f"Miss! Unfamiliar Context ($dist={dist:.2f}). Triggering Self-Improvement Loop!")
            
            gif_url = await gif_task
            
            # Fire GIF instantly so the streamer still gets a visual reaction on OBS
            await fire_reaction(
                gif_url, "", settings.reaction_display_duration, emotion, settings
            )
            
            # Start generating SFX to use next time!
            asyncio.create_task(self_improvement_routine(text, emotion, blueprint.giphy_tag or emotion, settings))

        return True

    except Exception as e:
        logger.error(f"Error in pipeline: {str(e)}")
        return False

async def main_loop(settings: Settings):
    """Main application loop."""
    # Initialize STT pipeline
    stt_pipeline = TranscriptionPipeline(settings)
    
    # Start overlay servers (WebSocket + HTTP)
    ws_server, http_runner = await start_servers(settings)
    
    try:
        # Start STT listening
        await stt_pipeline.start()
        logger.info("StreamReact is live! Listening for reactions...")
        
        while True:
            # Await next transcription from STT queue
            transcription: TranscriptionResult = await stt_pipeline.get_transcription()
            
            # Process transcription through the pipeline
            # Use create_task to not block the STT retrieval
            asyncio.create_task(process_transcription(transcription.text, settings))
            
    except KeyboardInterrupt:
        logger.info("Shutdown requested by user.")
    except Exception as e:
        logger.error(f"Main loop error: {str(e)}")
    finally:
        # Shutdown gracefully
        logger.info("Shutting down...")
        await stt_pipeline.stop()
        ws_server.close()
        await ws_server.wait_closed()
        await http_runner.cleanup()
        logger.info("StreamReact offline.")

async def test_mode(settings: Settings):
    """Run test reactions through the overlay."""
    logger.info("Starting test mode...")
    
    # Start overlay servers
    ws_server, http_runner = await start_servers(settings)
    
    # Wait for overlay to connect
    logger.info("Waiting 5 seconds for overlay to connect (Open http://localhost:3000/overlay.html)...")
    await asyncio.sleep(5)
    
    test_cases = [
        ("Ha ha, get it? Because it's a pun!", "joke"),
        ("OH MY GOD THAT WAS INSANE! CLUTCH PLAY!", "hype"),
        ("No no no, I pressed the wrong button again...", "cringe")
    ]
    
    for text, label in test_cases:
        logger.info(f"Testing reaction for: '{text}' ({label})")
        # For testing, we call the real pipeline with mock text
        success = await process_transcription(text, settings)
        if not success:
            logger.warning(f"Test reaction failed for: {label}")
        await asyncio.sleep(3)
    
    logger.info("Test mode complete. Keeping servers active for 30 seconds.")
    await asyncio.sleep(30)
    
    # Cleanup
    ws_server.close()
    await ws_server.wait_closed()
    await http_runner.cleanup()
    logger.info("Test servers shut down.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StreamReact Orchestrator")
    parser.add_argument("--test", action="store_true", help="Run test mode with mock data")
    args = parser.parse_args()
    
    try:
        if args.test:
            asyncio.run(test_mode(settings))
        else:
            asyncio.run(main_loop(settings))
    except KeyboardInterrupt:
        pass
