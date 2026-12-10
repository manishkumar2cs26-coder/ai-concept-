# AI Concept Explainer

A full-stack **FastAPI + Single-Page HTML/Tailwind/JavaScript** web application that explains any concept visually, interactively, theoretically, logically, and illustratively.

## Project Structure

```text
ai-concept-explainer/
├── main.py              # FastAPI server, Google Search grounding, Gemini Flash Image endpoint & static hosting
├── requirements.txt     # Python dependencies for Render deployment
├── README.md            # Setup & Render deployment documentation
└── static/
    └── index.html       # Responsive single-page frontend with Macro/Micro visuals, SVG diagrams, simulators & voice video player
```

## Local Setup & Run

```bash
cd ai-concept-explainer
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## Render Cloud Deployment

1. Push this directory to a GitHub repository (or upload the extracted folder).
2. Create a new **Web Service** on [Render](https://render.com).
3. Configure the service settings:
   - **Runtime:** Python 3
   - **Root Directory:** `ai-concept-explainer` (leave empty if `main.py` is at repository root)
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. *(Optional)* Add `GEMINI_API_KEY` under **Environment Variables** to enable live `gemini-2.5-flash` Google Search grounding and `gemini-2.5-flash-image` visual generation. Without a key, the app runs seamlessly using live Wikipedia & OpenAlex REST citations plus the procedural canvas engine.
