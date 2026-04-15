# StreamReact 🎙️🚀
> **Fully Autonomous AI Audio-Visual Producer for Solo Streamers**

If you are a solo streamer right now, your ability to compete with huge esports studio productions is effectively broken. Live streaming is an exhausting, multi-tasking nightmare. Solo creators are burning out trying to be the on-screen talent and the behind-the-scenes production crew. And because they can't afford massive production budgets, they get buried by the algorithm. 

**StreamReact is the solution.** By fully bridging unstructured voice data with real-time generative audio, it gives every solo creator their own autonomous AI production team.

Most of the automated streaming tools out there suffer from lag that feels "sus". It is incredibly embarrassing to manage a complex production board while engaging with a live audience. StreamReact fixes this.

## ✨ How It Works

- **Zero-Latency VA Heuristic Engine:** StreamReact uses a locally hosted, zero-millisecond Voice Activity heuristic engine for perfect zero-latency speaking detection.
- **Turbopuffer Vector Search:** It takes unstructured voice transcription and immediately uses Turbopuffer's Native ANN vector search to map it against historical reactions. The speed is absolutely insane!
- **Autonomous Self-Improvement Loop:** If your chat comes up with a brand new inside joke, the system checks Turbopuffer. If there is a semantic cache miss, it instantly leverages the ElevenLabs Sound Effects API to generate custom audio, and autonomously upserts it straight into the database to learn it for next time.

## 🛠 Tech Stack

- **Language:** Python 3.11+
- **Audio Capture:** `sounddevice` + `numpy` (cross-platform, replaces `pyaudio`)
- **AI / Embeddings:** `google-generativeai` (Gemini Flash for rapid classification, `text-embedding-004` for vectors)
- **Vector Database:** Turbopuffer (Native ANN vector search)
- **Speech-to-Text (STT):** `faster-whisper` (CTranslate2 Whisper port)
- **Generative Audio:** ElevenLabs Sound Effects API
- **Concurrency & Web:** `asyncio`, `websockets`, `aiohttp` for static overlay serving
- **Config:** `python-dotenv` + `pydantic`

## 📁 Repository Structure

- `src/orchestrator.py` — The core asynchronous pipeline runner.
- `src/overlay_server.py` — standalone AIOHTTP & Websocket server hosting the OBS overlay.
- `src/stt.py` — fast, local Whisper transcription.
- `src/search.py` & `src/classifier.py` — Turbopuffer vector ops and Gemini Flash categorization.
- `src/media.py` & `src/blueprints.py` — SFX caching and DB index seeding logic.
- `src/config.py` — Pydantic-based configuration management from environment variables.
- `overlay/` — HTML/JS web source designed specifically for OBS Studio integration.

## 🚀 Getting Started

1. **Clone & Configure**
   Copy the sample environment file and provide your secret keys:
   ```bash
   cp .env.sample .env
   # Make sure to set GEMINI_API_KEY, ELEVENLABS_API_KEY, TURBOPUFFER_API_KEY
   ```

2. **Install Dependencies**
   It's highly recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

3. **Initialize the AI Brain**
   Seed the Turbopuffer index and pre-generate the sound effects cache.
   ```bash
   python -m src.blueprints --seed
   python -m src.media --precache
   ```

4. **Launch the Producer**
   Run the full pipeline:
   ```bash
   python -m src.orchestrator
   ```
   *Alternatively, run only the overlay server with `python -m src.overlay_server`.*

5. **Connect OBS**
   Add a **Browser Source** in OBS Studio pointing to the overlay server (usually `http://127.0.0.1:8080/overlay.html`). Ensure you check "Control audio via OBS" if you wish to route audio to specific channels.

## 🧪 Testing

To run the unit tests, use the `pytest` command:
```bash
python -m pytest tests/
```

## 🤝 About the Creator

**Blaise** at [Paladinfront.com](https://paladinfront.com)
I run Paladinfront, a 6-figure AI agent and app development solo-agency. I don't just build hackathon prototypes—I engineer and scale production-ready AI infrastructure. 

*I am raising a $10,000 investment for 10% equity to push this architecture to the masses. Thank you everyone for the support. Let's revolutionize live streaming together.*
