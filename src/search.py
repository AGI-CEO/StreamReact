import asyncio
import logging
from typing import Optional
from google import genai
from turbopuffer import Turbopuffer
from pydantic import BaseModel
from src.config import Settings, settings
from src.blueprints import ReactionBlueprint

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class SearchResult(BaseModel):
    blueprint: ReactionBlueprint
    similarity_score: float

def embed_query(text: str, settings: Settings) -> list[float]:
    """Embed text for query using Google AI gemini-embedding-001 model."""
    client = genai.Client(api_key=settings.google_ai_api_key)
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=genai.types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )
    return response.embeddings[0].values

async def get_blueprint(emotion: str, transcript: str, settings: Settings) -> Optional[SearchResult]:
    """
    Search for the best matching reaction blueprint in turbopuffer based solely on transcript semantic similarity.
    """
    try:
        tpuf = Turbopuffer(api_key=settings.turbopuffer_api_key, region="gcp-us-central1")
        ns = tpuf.namespace("streamreact-blueprints")

        query_vec = await asyncio.to_thread(embed_query, transcript, settings)

        results = await asyncio.to_thread(
            ns.query,
            rank_by=("vector", "ANN", query_vec),
            top_k=1,
            filters=["emotion", "Eq", emotion],
            include_attributes=["sfx_prompt", "giphy_tag", "intensity", "context", "gaming_genre", "emotion"]
        )

        if not results.rows:
            logger.info(f"No blueprints found for emotion: {emotion}")
            return None

        top_result = results.rows[0]
        attrs = top_result.model_dump()
        
        # Construct blueprint from attributes
        blueprint = ReactionBlueprint(
            id=str(top_result.id),
            emotion=emotion,
            context=attrs.get("context", ""),
            sfx_prompt=attrs.get("sfx_prompt", ""),
            giphy_tag=attrs.get("giphy_tag", ""),
            intensity=attrs.get("intensity", "medium"),
            gaming_genre=attrs.get("gaming_genre", "")
        )

        # extract $dist from turbopuffer v1.21.0 model_dump
        score = attrs.get("$dist", 1.0)

        return SearchResult(
            blueprint=blueprint,
            similarity_score=float(score)
        )

    except Exception as e:
        logger.error(f"Error searching turbopuffer: {str(e)}")
        return None

async def upsert_new_reaction(blueprint: ReactionBlueprint, settings: Settings) -> bool:
    """
    Save a dynamically generated reaction blueprint into Turbopuffer for future autonomous cache hits.
    """
    try:
        tpuf = Turbopuffer(api_key=settings.turbopuffer_api_key, region="gcp-us-central1")
        ns = tpuf.namespace("streamreact-blueprints")
        
        # We embed the original spoken context (transcript) so we can match it next time!
        vector = await asyncio.to_thread(embed_query, blueprint.context, settings)
        
        payload = {
            "id": blueprint.id,
            "vector": vector,
            "emotion": blueprint.emotion,
            "context": blueprint.context,
            "sfx_prompt": blueprint.sfx_prompt,
            "giphy_tag": blueprint.giphy_tag,
            "intensity": blueprint.intensity,
            "gaming_genre": blueprint.gaming_genre
        }
        
        await asyncio.to_thread(ns.write, upsert_rows=[payload], distance_metric="cosine_distance")
        logger.info(f"Successfully upserted new self-improved blueprint: {blueprint.id}")
        return True
    except Exception as e:
        logger.error(f"Error upserting new blueprint to turbopuffer: {str(e)}")
        return False

if __name__ == "__main__":
    import asyncio
    import sys

    async def main():
        if len(sys.argv) < 3:
            print('Usage: python -m src.search <emotion> <text>')
            return

        emotion = sys.argv[1]
        text = sys.argv[2]
        
        result = await get_blueprint(emotion, text, settings)
        if result:
            print(f"Found match: {result.blueprint.id} (Distance: {result.similarity_score})")
            print(f"SFX Prompt: {result.blueprint.sfx_prompt}")
            print(f"Context: {result.blueprint.context}")
        else:
            print("No match found.")

    asyncio.run(main())
