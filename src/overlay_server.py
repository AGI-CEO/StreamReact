import asyncio
import json
import logging
from pathlib import Path
from typing import Set

import aiohttp
import aiohttp.web
import websockets
from src.config import Settings, settings

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent.parent
OVERLAY_DIR = BASE_DIR / "overlay"
SFX_CACHE_DIR = BASE_DIR / "sfx_cache"

# Global state for connected clients
connected_clients: Set[websockets.WebSocketServerProtocol] = set()

async def websocket_handler(websocket: websockets.WebSocketServerProtocol):
    """Handle incoming WebSocket connections."""
    connected_clients.add(websocket)
    logger.info(f"New overlay client connected. Total: {len(connected_clients)}")
    try:
        await websocket.wait_closed()
    finally:
        connected_clients.discard(websocket)
        logger.info(f"Overlay client disconnected. Total: {len(connected_clients)}")

async def fire_reaction(gif_url: str, sfx_filename: str, duration: float, emotion: str, settings: Settings):
    """Push a reaction event to all connected overlay clients."""
    if not connected_clients:
        logger.warning("No overlay clients connected. Reaction skipped.")
        return

    payload = {
        "gif_url": gif_url,
        "sfx_url": f"http://localhost:{settings.overlay_http_port}/sfx/{sfx_filename}",
        "duration": duration,
        "emotion": emotion
    }
    
    message = json.dumps(payload)
    if connected_clients:
        await asyncio.gather(*[client.send(message) for client in connected_clients], return_exceptions=True)
        logger.info(f"Fired reaction: {emotion} → {len(connected_clients)} clients")

async def create_http_app(settings: Settings) -> aiohttp.web.Application:
    """Create the aiohttp application for serving static files."""
    app = aiohttp.web.Application()
    
    # Serve overlay.html
    async def serve_overlay(request):
        return aiohttp.web.FileResponse(OVERLAY_DIR / "overlay.html")
    
    app.router.add_get("/overlay.html", serve_overlay)
    
    # Serve SFX cache directory
    app.router.add_static("/sfx/", path=SFX_CACHE_DIR, name="sfx")
    
    # Add CORS headers (middleware)
    @aiohttp.web.middleware
    async def cors_middleware(request, handler):
        response = await handler(request)
        response.headers["Access-Control-Allow-Origin"] = "*"
        return response
    
    app.middlewares.append(cors_middleware)
    
    return app

async def start_servers(settings: Settings):
    """Start both WebSocket and HTTP servers."""
    # Start WebSocket server
    ws_server = await websockets.serve(
        websocket_handler, 
        "localhost", 
        settings.overlay_ws_port
    )
    
    # Start HTTP server
    app = await create_http_app(settings)
    runner = aiohttp.web.AppRunner(app)
    await runner.setup()
    site = aiohttp.web.TCPSite(runner, "localhost", settings.overlay_http_port)
    await site.start()
    
    logger.info(f"Overlay URL: http://localhost:{settings.overlay_http_port}/overlay.html")
    logger.info(f"WebSocket: ws://localhost:{settings.overlay_ws_port}")
    
    return ws_server, runner

if __name__ == "__main__":
    # Test block
    async def main():
        await start_servers(settings)
        print("Servers running. Press Ctrl+C to stop.")
        try:
            while True:
                await asyncio.sleep(3600)
        except KeyboardInterrupt:
            print("Stopping servers...")

    asyncio.run(main())
