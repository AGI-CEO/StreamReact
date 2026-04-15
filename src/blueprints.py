import asyncio
import logging
import sys
import argparse
from typing import List
import types
from google import genai
from turbopuffer import Turbopuffer
from pydantic import BaseModel
from src.config import Settings, settings
from src.classifier import EmotionLabel

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class ReactionBlueprint(BaseModel):
    id: str
    emotion: str          # matches EmotionLabel values
    context: str          # description of the scenario
    sfx_prompt: str       # detailed ElevenLabs SFX prompt
    giphy_tag: str        # Giphy search tag
    intensity: str        # "low", "medium", "high"
    gaming_genre: str     # "any", "fps", "moba", "survival", etc.

REACTION_BLUEPRINTS = [
    # JOKE (8)
    ReactionBlueprint(id="r001", emotion=EmotionLabel.JOKE, context="streamer tells a bad pun or dad joke", sfx_prompt="rimshot ba dum tss comedic drum fill", giphy_tag="laughing", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r002", emotion=EmotionLabel.JOKE, context="self-deprecating humor or streamer makes fun of themselves", sfx_prompt="comedic slide whistle down and up", giphy_tag="self roast", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r003", emotion=EmotionLabel.JOKE, context="chat roasts the streamer for a funny mistake", sfx_prompt="crowd laughter and pointing fingers sound", giphy_tag="roasted", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r004", emotion=EmotionLabel.JOKE, context="accidental comedy or funny physics moment in game", sfx_prompt="boing spring bounce sound effect", giphy_tag="funny fail", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r005", emotion=EmotionLabel.JOKE, context="streamer makes a meme reference", sfx_prompt="pixelated 8-bit game melody celebration", giphy_tag="meme", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r006", emotion=EmotionLabel.JOKE, context="funny innuendo or accidental double entendre", sfx_prompt="suggestive jazz saxophone riff", giphy_tag="wink", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r007", emotion=EmotionLabel.JOKE, context="callback joke to an earlier moment in the stream", sfx_prompt="light bulb ding sound effect", giphy_tag="callback", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r008", emotion=EmotionLabel.JOKE, context="streamer tells a joke that completely bombs", sfx_prompt="crickets chirping in silence sound", giphy_tag="crickets", intensity="high", gaming_genre="any"),

    # HYPE (8)
    ReactionBlueprint(id="r009", emotion=EmotionLabel.HYPE, context="clutch kill or epic play in the last second", sfx_prompt="intense bass drop with crowd roar", giphy_tag="clutch", intensity="high", gaming_genre="fps"),
    ReactionBlueprint(id="r010", emotion=EmotionLabel.HYPE, context="win screen or victory celebration", sfx_prompt="stadium cheers and airhorn blast", giphy_tag="victory", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r011", emotion=EmotionLabel.HYPE, context="streamer ranks up in competitive mode", sfx_prompt="angelic choir and golden light chime", giphy_tag="rank up", intensity="high", gaming_genre="moba"),
    ReactionBlueprint(id="r012", emotion=EmotionLabel.HYPE, context="team ace or full squad wipe", sfx_prompt="siren blast and energetic drum roll", giphy_tag="squad wipe", intensity="high", gaming_genre="fps"),
    ReactionBlueprint(id="r013", emotion=EmotionLabel.HYPE, context="speedrun personal best or world record pace", sfx_prompt="fast paced techno beat with cheers", giphy_tag="speedrun", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r014", emotion=EmotionLabel.HYPE, context="rare loot drop or legendary item find", sfx_prompt="magical sparkling treasure opening sound", giphy_tag="loot", intensity="medium", gaming_genre="survival"),
    ReactionBlueprint(id="r015", emotion=EmotionLabel.HYPE, context="boss kill after many attempts", sfx_prompt="orchestral finale and triumphant horns", giphy_tag="boss kill", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r016", emotion=EmotionLabel.HYPE, context="epic comeback from a losing position", sfx_prompt="rising synth wave and crowd chanting", giphy_tag="comeback", intensity="high", gaming_genre="any"),

    # RAGE (6)
    ReactionBlueprint(id="r017", emotion=EmotionLabel.RAGE, context="death streak or dying repeatedly in the same spot", sfx_prompt="distorted explosion and glass breaking", giphy_tag="rage", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r018", emotion=EmotionLabel.RAGE, context="lag spike causes an unfair death", sfx_prompt="glitchy digital noise and static crash", giphy_tag="lag", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r019", emotion=EmotionLabel.RAGE, context="teammate throws the game or makes a huge mistake", sfx_prompt="facepalm thud and deep sigh", giphy_tag="bad teammate", intensity="medium", gaming_genre="moba"),
    ReactionBlueprint(id="r020", emotion=EmotionLabel.RAGE, context="unfair game mechanic or bug ruins progress", sfx_prompt="angry shout and heavy metal riff", giphy_tag="game bug", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r021", emotion=EmotionLabel.RAGE, context="killed by a camper or cheap tactic", sfx_prompt="sharp sting and heavy breathing", giphy_tag="camper", intensity="high", gaming_genre="fps"),
    ReactionBlueprint(id="r022", emotion=EmotionLabel.RAGE, context="game disconnects at a critical moment", sfx_prompt="system error beep and silence", giphy_tag="disconnect", intensity="high", gaming_genre="any"),

    # CRINGE (6)
    ReactionBlueprint(id="r023", emotion=EmotionLabel.CRINGE, context="embarrassing death from fall damage", sfx_prompt="cartoonish whistling fall and splat sound", giphy_tag="fall damage", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r024", emotion=EmotionLabel.CRINGE, context="missing an easy shot or simple task", sfx_prompt="sad trombone wah wah wah", giphy_tag="missed shot", intensity="low", gaming_genre="fps"),
    ReactionBlueprint(id="r025", emotion=EmotionLabel.CRINGE, context="pressing the wrong button at the worst time", sfx_prompt="electronic buzzer error sound", giphy_tag="wrong button", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r026", emotion=EmotionLabel.CRINGE, context="accidental friendly fire kill", sfx_prompt="awkward silence and cough sound", giphy_tag="friendly fire", intensity="medium", gaming_genre="fps"),
    ReactionBlueprint(id="r027", emotion=EmotionLabel.CRINGE, context="failed clip or botched highlight attempt", sfx_prompt="record scratch and vinyl stop", giphy_tag="fail", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r028", emotion=EmotionLabel.CRINGE, context="streamer says something awkward to chat", sfx_prompt="crickets chirping and wind blowing", giphy_tag="awkward", intensity="low", gaming_genre="any"),

    # WHOLESOME (5)
    ReactionBlueprint(id="r029", emotion=EmotionLabel.WHOLESOME, context="thanking a new subscriber or follower", sfx_prompt="sparkly bell chime and warm pad", giphy_tag="heart", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r030", emotion=EmotionLabel.WHOLESOME, context="community moment or positive chat interaction", sfx_prompt="crowd aww and gentle piano", giphy_tag="wholesome", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r031", emotion=EmotionLabel.WHOLESOME, context="nostalgic memory about a game or stream", sfx_prompt="soft acoustic guitar melody", giphy_tag="nostalgia", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r032", emotion=EmotionLabel.WHOLESOME, context="complimenting chat or a specific viewer", sfx_prompt="magical harp glissando", giphy_tag="love", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r033", emotion=EmotionLabel.WHOLESOME, context="reaching a stream milestone like 100 subs", sfx_prompt="pop of confetti and cheering", giphy_tag="celebrate", intensity="medium", gaming_genre="any"),

    # SARCASTIC (5)
    ReactionBlueprint(id="r034", emotion=EmotionLabel.SARCASTIC, context="mock celebration for a very minor achievement", sfx_prompt="single golf clap and slow applause", giphy_tag="slow clap", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r035", emotion=EmotionLabel.SARCASTIC, context="an 'of course' moment when something expected goes wrong", sfx_prompt="sarcastic cartoon laugh", giphy_tag="obviously", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r036", emotion=EmotionLabel.SARCASTIC, context="backhanded compliment to a teammate or opponent", sfx_prompt="cheeky kazoo honk", giphy_tag="sarcastic", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r037", emotion=EmotionLabel.SARCASTIC, context="fake surprise at something obvious", sfx_prompt="over-the-top dramatic gasp", giphy_tag="shocker", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r038", emotion=EmotionLabel.SARCASTIC, context="ironic praise for a bad play", sfx_prompt="triumphant trumpet but out of tune", giphy_tag="nice one", intensity="low", gaming_genre="any"),

    # SHOCKED (6)
    ReactionBlueprint(id="r039", emotion=EmotionLabel.SHOCKED, context="unexpected plot twist in a story game", sfx_prompt="low cinematic braam sound effect", giphy_tag="plot twist", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r040", emotion=EmotionLabel.SHOCKED, context="jumpscare in a horror game", sfx_prompt="loud sharp violin screech", giphy_tag="jumpscare", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r041", emotion=EmotionLabel.SHOCKED, context="witnessing a world record or impossible play", sfx_prompt="dramatic orchestral hit", giphy_tag="mind blown", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r042", emotion=EmotionLabel.SHOCKED, context="making an impossible shot by pure luck", sfx_prompt="deep bass thud and echo", giphy_tag="wow", intensity="medium", gaming_genre="fps"),
    ReactionBlueprint(id="r043", emotion=EmotionLabel.SHOCKED, context="huge surprise raid from another streamer", sfx_prompt="party horn and crowd gasp", giphy_tag="raid", intensity="medium", gaming_genre="any"),
    ReactionBlueprint(id="r044", emotion=EmotionLabel.SHOCKED, context="betrayal by a teammate or friendly NPC", sfx_prompt="stabbing sound and dramatic piano", giphy_tag="betrayed", intensity="medium", gaming_genre="any"),

    # SUS (6)
    ReactionBlueprint(id="r045", emotion=EmotionLabel.SUS, context="suspecting another player is cheating", sfx_prompt="mysterious low hum and suspicion", giphy_tag="suspicious", intensity="medium", gaming_genre="fps"),
    ReactionBlueprint(id="r046", emotion=EmotionLabel.SUS, context="suspiciously lucky play by the streamer", sfx_prompt="dramatic suspenseful violin pluck", giphy_tag="sus", intensity="low", gaming_genre="any"),
    ReactionBlueprint(id="r047", emotion=EmotionLabel.SUS, context="how did that shot hit? hitreg suspicion", sfx_prompt="confused electronic chirp", giphy_tag="hitreg", intensity="medium", gaming_genre="fps"),
    ReactionBlueprint(id="r048", emotion=EmotionLabel.SUS, context="wall hack or aimbot accusation", sfx_prompt="radar ping and scanning sound", giphy_tag="aimbot", intensity="high", gaming_genre="fps"),
    ReactionBlueprint(id="r049", emotion=EmotionLabel.SUS, context="imposter reveal in Among Us or social game", sfx_prompt="dramatic sting among us kill sound", giphy_tag="imposter", intensity="high", gaming_genre="any"),
    ReactionBlueprint(id="r050", emotion=EmotionLabel.SUS, context="chat being suspicious of the streamer", sfx_prompt="eyebrow raise sound effect", giphy_tag="looking", intensity="low", gaming_genre="any"),
]

def embed_text(text: str, settings: Settings) -> List[float]:
    """Embed text using Google AI gemini-embedding-001 model."""
    client = genai.Client(api_key=settings.google_ai_api_key)
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=genai.types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )
    return response.embeddings[0].values

async def seed_index(settings: Settings) -> int:
    """Seed the turbopuffer index with blueprints."""
    try:
        tpuf = Turbopuffer(api_key=settings.turbopuffer_api_key, region="gcp-us-central1")
        ns = tpuf.namespace("streamreact-blueprints")

        total_blueprints = len(REACTION_BLUEPRINTS)
        batch_size = 10
        count = 0

        for i in range(0, total_blueprints, batch_size):
            batch = REACTION_BLUEPRINTS[i:i + batch_size]
            vectors = []
            
            for bp in batch:
                embedding = embed_text(bp.context, settings)
                vectors.append({
                    "id": bp.id,
                    "vector": embedding,
                    "emotion": bp.emotion,
                    "sfx_prompt": bp.sfx_prompt,
                    "giphy_tag": bp.giphy_tag,
                    "intensity": bp.intensity,
                    "gaming_genre": bp.gaming_genre,
                    "context": bp.context
                })
            
            ns.write(upsert_rows=vectors, distance_metric="cosine_distance")
            count += len(batch)
            logger.info(f"Indexed {count}/{total_blueprints} blueprints")
            
            if i + batch_size < total_blueprints:
                await asyncio.sleep(1)  # Delay between batches to avoid rate limits

        return count

    except Exception as e:
        logger.error(f"Error seeding index: {str(e)}")
        return 0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage Reaction Blueprints")
    parser.add_argument("--seed", action="store_true", help="Seed the turbopuffer index")
    parser.add_argument("--list", action="store_true", help="List all blueprint IDs and contexts")
    args = parser.parse_args()

    if args.seed:
        async def main():
            count = await seed_index(settings)
            print(f"Successfully indexed {count} blueprints")
        asyncio.run(main())
    elif args.list:
        for bp in REACTION_BLUEPRINTS:
            print(f"{bp.id} [{bp.emotion}]: {bp.context}")
    else:
        parser.print_help()
