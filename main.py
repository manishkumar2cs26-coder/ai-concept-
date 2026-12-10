import base64
import hashlib
import json
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"

app = FastAPI(
    title="AI Concept Explainer API",
    description="Grounded multi-modal concept explanation engine with Google Search grounding, Gemini Flash Image synthesis, interactive diagrams, adaptive simulators, and documentary storyboards.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExplainRequest(BaseModel):
    concept: str = Field(..., min_length=1, max_length=200)
    seed: int = Field(default=1, ge=1, le=999999)


class ImageGenerateRequest(BaseModel):
    concept: str = Field(..., min_length=1, max_length=200)
    view_type: str = Field(..., pattern="^(macro|micro)$")
    domain: str = Field(default="general", max_length=80)
    visual_prompt: str = Field(default="", max_length=1000)
    seed: int = Field(default=1, ge=1, le=999999)


def get_gemini_api_key() -> Optional[str]:
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    return key.strip() or None


def classify_domain(concept: str, summary_text: str = "") -> Dict[str, Any]:
    text = f"{concept} {summary_text}".lower()
    rules = [
        (
            "mathematics",
            "Mathematics & Quantitative Analysis",
            True,
            "wave_fourier",
            ["math", "calculus", "fourier", "algebra", "geometry", "integral", "derivative", "matrix", "eigen", "probability", "statistics", "prime", "topology", "equation", "sine", "cosine", "logarithm", "series", "vector", "theorem"],
            [
                {"latex": r"\hat{f}(\xi) = \int_{-\infty}^{\infty} f(x)\, e^{-2\pi i x \xi}\, dx", "name": "Continuous Fourier Transform", "variables": "f(x) = time/space signal, f̂(ξ) = frequency spectrum, ξ = frequency (Hz)"},
                {"latex": r"f(x) = a_0 + \sum_{n=1}^{N} \left(a_n \cos(n\omega x) + b_n \sin(n\omega x)\right)", "name": "Harmonic Series Expansion", "variables": "ω = fundamental angular frequency, n = harmonic order, a_n & b_n = spectral weights"},
            ],
        ),
        (
            "physics",
            "Physics & Fundamental Mechanics",
            True,
            "wave_interference",
            ["quantum", "physics", "relativity", "gravity", "black hole", "photon", "electron", "wave", "thermodynamics", "entropy", "electromagnetic", "optics", "force", "momentum", "energy", "spacetime", "entanglement", "nuclear", "laser"],
            [
                {"latex": r"E = \hbar \omega = \frac{hc}{\lambda}", "name": "Planck–Einstein Energy Relation", "variables": "E = quantum energy, ħ = reduced Planck constant, ω = angular frequency, λ = wavelength"},
                {"latex": r"i\hbar \frac{\partial}{\partial t}\Psi(\mathbf{r},t) = \hat{H}\Psi(\mathbf{r},t)", "name": "Time-Dependent Schrödinger Equation", "variables": "Ψ = state wavefunction, Ĥ = Hamiltonian total energy operator"},
            ],
        ),
        (
            "computer_science",
            "Computer Science & Artificial Intelligence",
            True,
            "neural_activation",
            ["ai", "neural", "transformer", "attention", "algorithm", "encryption", "cryptography", "blockchain", "compiler", "database", "machine learning", "deep learning", "backpropagation", "llm", "network", "binary", "sorting", "recursion", "turing", "cpu", "gpu"],
            [
                {"latex": r"\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V", "name": "Scaled Dot-Product Self-Attention", "variables": "Q = queries, K = keys, V = values, d_k = key dimension scaling factor"},
                {"latex": r"\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}(\theta_t)", "name": "Gradient Descent Optimization", "variables": "θ = model parameters, η = learning rate, ∇L = loss gradient"},
            ],
        ),
        (
            "biology",
            "Biology, Genetics & Life Sciences",
            False,
            "cellular_flow",
            ["crispr", "dna", "rna", "cell", "mitochondria", "photosynthesis", "protein", "enzyme", "neuron", "synapse", "immune", "virus", "bacteria", "evolution", "gene", "genome", "heart", "brain", "metabolism", "ecology"],
            [
                {"latex": r"\text{DNA} \xrightarrow{\text{Transcription}} \text{mRNA} \xrightarrow{\text{Translation}} \text{Polypeptide}", "name": "Central Dogma of Molecular Biology", "variables": "RNA Polymerase transcribes template strand; Ribosome decodes codons"},
                {"latex": r"v = \frac{V_{\max}[S]}{K_m + [S]}", "name": "Michaelis–Menten Enzyme Kinetics", "variables": "v = reaction rate, [S] = substrate concentration, K_m = affinity constant"},
            ],
        ),
        (
            "economics",
            "Economics, Finance & Game Theory",
            True,
            "supply_demand",
            ["economics", "inflation", "supply", "demand", "gdp", "interest rate", "market", "game theory", "nash", "elasticity", "monetary", "fiscal", "trade", "capital", "currency", "option", "portfolio"],
            [
                {"latex": r"Q_d(P) = a - bP, \quad Q_s(P) = c + dP \implies P^* = \frac{a - c}{b + d}", "name": "Market Clearing Equilibrium", "variables": "P* = equilibrium price, Q_d = quantity demanded, Q_s = quantity supplied"},
                {"latex": r"MV = PY", "name": "Quantity Theory of Money", "variables": "M = money supply, V = velocity of circulation, P = price level, Y = real output"},
            ],
        ),
    ]

    for key, label, is_math, sim_type, keywords, default_formulas in rules:
        if any(kw in text for kw in keywords):
            return {
                "domain_key": key,
                "domain_label": label,
                "is_quantitative": is_math,
                "simulator_mode": sim_type,
                "formulas": default_formulas,
            }

    return {
        "domain_key": "general",
        "domain_label": "Interdisciplinary Systems & Conceptual Analysis",
        "is_quantitative": False,
        "simulator_mode": "system_dynamics",
        "formulas": [
            {
                "latex": r"S(t+1) = \Phi\big(S(t),\, I(t),\, \kappa\big)",
                "name": "System State Transition Law",
                "variables": "S(t) = internal state at step t, I(t) = external input stimulus, κ = coupling feedback gain",
            }
        ],
    }


async def fetch_verified_web_sources(concept: str) -> Dict[str, Any]:
    """Fetch authentic summary & verifiable citations from MediaWiki API and OpenAlex."""
    sources: List[Dict[str, str]] = []
    wiki_extract = ""
    wiki_description = ""
    wiki_title = concept.strip()
    wiki_thumbnail = ""

    headers = {
        "User-Agent": "AIConceptExplainerBot/2.0 (https://github.com/manishkumar2cs26-coder/ai-concept; educational-app)",
        "Accept": "application/json",
    }
    async with httpx.AsyncClient(timeout=9.0, follow_redirects=True, headers=headers) as client:
        # 1. MediaWiki Search + Extracts + PageImages API (reliable from cloud servers)
        try:
            search_url = (
                "https://en.wikipedia.org/w/api.php?action=opensearch&format=json&limit=3&search="
                + urllib.parse.quote(concept)
            )
            sr = await client.get(search_url)
            if sr.status_code == 200:
                sdata = sr.json()
                titles = sdata[1] if len(sdata) > 1 else []
                urls = sdata[3] if len(sdata) > 3 else []
                if titles:
                    wiki_title = titles[0]
                    query_url = (
                        "https://en.wikipedia.org/w/api.php?action=query&format=json"
                        "&prop=extracts|description|pageimages&exintro=1&explaintext=1"
                        "&redirects=1&pithumbsize=1024&titles="
                        + urllib.parse.quote(wiki_title)
                    )
                    wr = await client.get(query_url)
                    if wr.status_code == 200:
                        pages = wr.json().get("query", {}).get("pages", {})
                        for _, pinfo in pages.items():
                            wiki_extract = pinfo.get("extract", "") or ""
                            wiki_description = pinfo.get("description", "") or ""
                            wiki_thumbnail = (pinfo.get("thumbnail") or {}).get("source", "")
                            canonical_title = pinfo.get("title", wiki_title)
                            page_url = urls[0] if urls else f"https://en.wikipedia.org/wiki/{urllib.parse.quote(canonical_title.replace(' ', '_'))}"
                            sources.append(
                                {
                                    "title": f"Wikipedia: {canonical_title}",
                                    "url": page_url,
                                    "publisher": "Wikipedia Encyclopedia",
                                    "snippet": wiki_description or wiki_extract[:160],
                                }
                            )
                            break
                for idx in range(1, min(len(titles), 3)):
                    sources.append(
                        {
                            "title": f"Wikipedia Related: {titles[idx]}",
                            "url": urls[idx],
                            "publisher": "Wikipedia Encyclopedia",
                            "snippet": f"Verified reference article on {titles[idx]}",
                        }
                    )
        except Exception:
            pass

        # 2. OpenAlex Academic Works API for peer-reviewed literature citations
        try:
            oa_url = f"https://api.openalex.org/works?search={urllib.parse.quote(concept)}&per-page=2"
            oar = await client.get(oa_url)
            if oar.status_code == 200:
                results = oar.json().get("results", [])
                for work in results:
                    w_title = work.get("display_name")
                    doi = work.get("doi") or work.get("id")
                    pub_year = work.get("publication_year", "")
                    if w_title and doi:
                        sources.append(
                            {
                                "title": f"{w_title} ({pub_year})" if pub_year else w_title,
                                "url": doi,
                                "publisher": "OpenAlex Scholarly Index",
                                "snippet": "Peer-reviewed academic publication indexed in OpenAlex.",
                            }
                        )
        except Exception:
            pass

    if not sources:
        q = urllib.parse.quote(concept)
        sources = [
            {
                "title": f"Google Scholar Literature Search: {concept}",
                "url": f"https://scholar.google.com/scholar?q={q}",
                "publisher": "Google Scholar",
                "snippet": "Academic papers and foundational citations.",
            },
            {
                "title": f"Encyclopedia Britannica Search: {concept}",
                "url": f"https://www.britannica.com/search?query={q}",
                "publisher": "Britannica",
                "snippet": "Verified encyclopedic reference.",
            },
        ]

    return {
        "wiki_title": wiki_title,
        "wiki_extract": wiki_extract,
        "wiki_description": wiki_description,
        "wiki_thumbnail": wiki_thumbnail,
        "sources": sources,
    }


def build_structured_payload(
    concept: str,
    seed: int,
    web_data: Dict[str, Any],
    gemini_json: Optional[Dict[str, Any]] = None,
    grounding_mode: str = "Live Web Knowledge & Analytical Engine",
) -> Dict[str, Any]:
    wiki_extract = web_data.get("wiki_extract", "").strip()
    wiki_desc = web_data.get("wiki_description", "").strip()
    sources = web_data.get("sources", [])

    domain_info = classify_domain(concept, f"{wiki_desc} {wiki_extract}")
    clean_concept = concept.strip()

    if gemini_json:
        merged_sources = gemini_json.get("sources") or []
        seen_urls = {s.get("url") for s in merged_sources if s.get("url")}
        for s in sources:
            if s.get("url") not in seen_urls:
                merged_sources.append(s)
                seen_urls.add(s.get("url"))
        gemini_json["sources"] = merged_sources[:6]
        gemini_json["grounding_mode"] = grounding_mode
        gemini_json["seed"] = seed
        return gemini_json

    if wiki_extract:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", wiki_extract) if s.strip()]
        exec_summary = " ".join(sentences[:3])
        theory_detail = " ".join(sentences[2:6]) if len(sentences) > 2 else exec_summary
    else:
        exec_summary = (
            f"{clean_concept} is a foundational concept within {domain_info['domain_label']}. "
            f"It defines how core components interact under well-specified rules to produce observable, reproducible structure and behavior."
        )
        theory_detail = (
            f"At a theoretical level, {clean_concept} connects macroscopic observable behavior with underlying structural mechanisms. "
            f"Analyzing its inputs, state transitions, and boundary conditions reveals why small parameter changes reshape system-wide outcomes."
        )

    logical_steps = [
        {
            "step": "01 • Foundational Premise",
            "title": f"Core Definition of {clean_concept}",
            "detail": wiki_desc.capitalize() + "." if wiki_desc else f"Establishes the primary entities, state variables, and domain boundaries governing {clean_concept}.",
        },
        {
            "step": "02 • Underlying Mechanism",
            "title": "Internal Interaction & Coupling",
            "detail": f"Describes how constituent elements exchange energy, information, or structural constraints inside {clean_concept}.",
        },
        {
            "step": "03 • Emergent Behavior",
            "title": "Macroscopic Observable Outcome",
            "detail": f"Explains how micro-level interactions aggregate into measurable patterns, equilibria, or dynamic responses.",
        },
        {
            "step": "04 • Real-World Verification",
            "title": "Practical Application & Edge Cases",
            "detail": f"Demonstrates how scientists, engineers, or practitioners test, measure, and apply {clean_concept} in real systems.",
        },
    ]

    diagram_nodes = [
        {"id": "n1", "label": "Input / Stimulus", "role": "Boundary Condition", "detail": f"Initial energy, data, or perturbation entering the {clean_concept} system."},
        {"id": "n2", "label": "Core Engine", "role": "Primary Mechanism", "detail": f"Central transformation rule executing the defining logic of {clean_concept}."},
        {"id": "n3", "label": "Regulation / Feedback", "role": "Constraint & Stability", "detail": "Modulates amplification, damping, or conservation laws across states."},
        {"id": "n4", "label": "Observable Output", "role": "Macro Phenomenon", "detail": f"Measurable pattern or structural state produced by {clean_concept}."},
    ]
    diagram_edges = [
        {"from": "n1", "to": "n2", "label": "drives"},
        {"from": "n2", "to": "n4", "label": "generates"},
        {"from": "n4", "to": "n3", "label": "feeds back"},
        {"from": "n3", "to": "n2", "label": "modulates"},
    ]

    video_scenes = [
        {
            "scene_number": 1,
            "title": f"What Is {clean_concept}?",
            "visual_cue": "Macro Perspective & Real-World Context",
            "narration": f"Welcome to a visual deep dive into {clean_concept}. {exec_summary}",
            "accent": "#F59E0B",
        },
        {
            "scene_number": 2,
            "title": "Inside the Mechanism",
            "visual_cue": "Microscopic Cross-Section & Governing Law",
            "narration": f"Zooming into the micro-scale, {theory_detail}",
            "accent": "#A21CAF",
        },
        {
            "scene_number": 3,
            "title": "Logical Architecture & Feedback",
            "visual_cue": "Causal Node Flow & Regulation",
            "narration": f"Logically, {clean_concept} operates through four linked stages: initial input conditions drive the core mechanism, which generates observable output while feedback loops maintain system balance.",
            "accent": "#0D9488",
        },
        {
            "scene_number": 4,
            "title": "Interactive Exploration & Mastery",
            "visual_cue": "Dynamic Parameter Simulation",
            "narration": f"You can now adjust the live parameters in the simulator below or regenerate the macro and micro visuals to test how {clean_concept} responds across conditions.",
            "accent": "#E11D48",
        },
    ]

    return {
        "concept": clean_concept,
        "seed": seed,
        "grounding_mode": grounding_mode,
        "domain_key": domain_info["domain_key"],
        "domain_label": domain_info["domain_label"],
        "is_quantitative": domain_info["is_quantitative"],
        "simulator_mode": domain_info["simulator_mode"],
        "tagline": wiki_desc.capitalize() if wiki_desc else f"Multi-Modal Visual, Logical & Mathematical Exploration of {clean_concept}",
        "executive_summary": exec_summary,
        "theoretical_foundations": theory_detail,
        "logical_steps": logical_steps,
        "formulas": domain_info["formulas"],
        "macro_scene": {
            "title": f"Macro Perspective: {clean_concept} in Context",
            "subtitle": "Big-picture systemic scale, environment, and observable phenomena",
            "prompt": f"Cinematic educational scientific illustration showing the macroscopic real-world view of {clean_concept}, clean editorial science aesthetic, luminous warm lighting, high detail, no text labels",
            "key_observations": [
                f"Displays {clean_concept} operating at full environmental or systemic scale",
                "Highlights boundary interactions and macroscopic symmetry",
                "Connects abstract theory directly to observable reality",
            ],
        },
        "micro_scene": {
            "title": f"Micro Cross-Section: Internal Mechanics of {clean_concept}",
            "subtitle": "Sub-structural anatomy, local interactions, and governing equations",
            "prompt": f"Detailed microscopic cross-section scientific visualization of the internal mechanism of {clean_concept}, glowing energy pathways, precision cutaway diagram illustration, luminous palette, no text",
            "functioning_steps": [
                "Local state variables interact across microscopic gradients",
                "Conservation and coupling rules govern step-by-step energy/signal transfer",
                "Quantitative formulas below model the exact micro-scale behavior",
            ],
        },
        "diagram": {
            "title": f"Causal & Structural Architecture of {clean_concept}",
            "topology": "feedback_loop" if seed % 2 == 1 else "hierarchical_pipeline",
            "nodes": diagram_nodes,
            "edges": diagram_edges,
        },
        "video_scenes": video_scenes,
        "sources": sources[:6],
    }


@app.get("/")
async def serve_index():
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found")
    return FileResponse(STATIC_INDEX)


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "gemini_configured": bool(get_gemini_api_key()),
        "service": "AI Concept Explainer",
        "version": "2.0.0",
    }


@app.post("/api/explain")
async def explain_concept(payload: ExplainRequest):
    concept = payload.concept.strip()
    if not concept:
        raise HTTPException(status_code=422, detail="Concept cannot be empty")

    web_data = await fetch_verified_web_sources(concept)
    api_key = get_gemini_api_key()

    if api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            prompt = f"""
Explain the concept "{concept}" (variation seed {payload.seed}) thoroughly, accurately, and illustratively.
Use Google Search grounding to verify facts, definitions, formulas, and authentic web references.
Return ONLY valid JSON matching this exact structure (no markdown code fences):
{{
  "concept": "{concept}",
  "domain_key": "mathematics|physics|computer_science|biology|economics|general",
  "domain_label": "Human readable subject discipline",
  "is_quantitative": true or false,
  "simulator_mode": "wave_fourier|wave_interference|neural_activation|supply_demand|cellular_flow|system_dynamics",
  "tagline": "Crisp one-sentence conceptual hook",
  "executive_summary": "3-4 sentence verified theoretical synthesis",
  "theoretical_foundations": "Detailed explanation of underlying principles and why it works",
  "logical_steps": [
    {{"step": "01 • Premise", "title": "...", "detail": "..."}},
    {{"step": "02 • Mechanism", "title": "...", "detail": "..."}},
    {{"step": "03 • Emergence", "title": "...", "detail": "..."}},
    {{"step": "04 • Application", "title": "...", "detail": "..."}}
  ],
  "formulas": [
    {{"latex": "LaTeX equation", "name": "Equation name", "variables": "Variable definitions"}}
  ],
  "macro_scene": {{
    "title": "Macro Perspective title",
    "subtitle": "Big-picture context",
    "prompt": "Detailed image prompt for macro view without embedded text",
    "key_observations": ["obs 1", "obs 2", "obs 3"]
  }},
  "micro_scene": {{
    "title": "Micro Cross-Section title",
    "subtitle": "Internal mechanism view",
    "prompt": "Detailed image prompt for microscopic/internal cross-section view without embedded text",
    "functioning_steps": ["step 1", "step 2", "step 3"]
  }},
  "diagram": {{
    "title": "Structural Diagram title",
    "topology": "feedback_loop",
    "nodes": [
      {{"id": "n1", "label": "...", "role": "...", "detail": "..."}},
      {{"id": "n2", "label": "...", "role": "...", "detail": "..."}},
      {{"id": "n3", "label": "...", "role": "...", "detail": "..."}},
      {{"id": "n4", "label": "...", "role": "...", "detail": "..."}}
    ],
    "edges": [
      {{"from": "n1", "to": "n2", "label": "..."}},
      {{"from": "n2", "to": "n4", "label": "..."}},
      {{"from": "n4", "to": "n3", "label": "..."}},
      {{"from": "n3", "to": "n2", "label": "..."}}
    ]
  }},
  "video_scenes": [
    {{"scene_number": 1, "title": "...", "visual_cue": "...", "narration": "...", "accent": "#F59E0B"}},
    {{"scene_number": 2, "title": "...", "visual_cue": "...", "narration": "...", "accent": "#A21CAF"}},
    {{"scene_number": 3, "title": "...", "visual_cue": "...", "narration": "...", "accent": "#0D9488"}},
    {{"scene_number": 4, "title": "...", "visual_cue": "...", "narration": "...", "accent": "#E11D48"}}
  ]
}}
"""
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.4,
                ),
            )

            raw_text = (response.text or "").strip()
            raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
            raw_text = re.sub(r"\s*```$", "", raw_text)
            parsed = json.loads(raw_text)

            grounded_sources: List[Dict[str, str]] = []
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                gm = getattr(candidates[0], "grounding_metadata", None)
                chunks = getattr(gm, "grounding_chunks", None) or []
                for ch in chunks:
                    web = getattr(ch, "web", None)
                    if web and getattr(web, "uri", None):
                        grounded_sources.append(
                            {
                                "title": getattr(web, "title", None) or "Google Search Verified Source",
                                "url": web.uri,
                                "publisher": "Google Search Grounding",
                                "snippet": "Verified web citation returned by Gemini Search Grounding.",
                            }
                        )
            if grounded_sources:
                parsed["sources"] = grounded_sources

            return build_structured_payload(
                concept=concept,
                seed=payload.seed,
                web_data=web_data,
                gemini_json=parsed,
                grounding_mode="Gemini 2.5 Flash + Google Search Grounding",
            )
        except Exception:
            pass

    return build_structured_payload(
        concept=concept,
        seed=payload.seed,
        web_data=web_data,
        gemini_json=None,
        grounding_mode="Verified Wikipedia & OpenAlex Live Grounding",
    )


@app.post("/api/generate-image")
async def generate_concept_image(payload: ImageGenerateRequest):
    """Generate a dynamic Macro or Micro AI image via Gemini Flash Image (or Imagen 3) when GEMINI_API_KEY
    is configured on a paid tier, with automatic cloud AI image synthesis fallback so every global visitor
    receives a real generated visual even without Google Cloud billing."""
    api_key = get_gemini_api_key()
    digest = hashlib.sha256(f"{payload.concept}:{payload.view_type}:{payload.seed}".encode()).hexdigest()

    style_angle = (
        "wide panoramic establishing perspective showing real-world macroscopic context"
        if payload.view_type == "macro"
        else "ultra-detailed microscopic internal cutaway cross-section showing internal mechanism and energy flow"
    )
    full_prompt = (
        f"{payload.visual_prompt or payload.concept}. "
        f"Create a {style_angle} for '{payload.concept}' in the domain of {payload.domain}. "
        f"Editorial scientific illustration, crisp composition, rich lighting, no text or watermarks."
    )

    # 1. Try Gemini Image Generation Models (gemini-3.1-flash-image, gemini-2.5-flash-image)
    if api_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
            for model_name in ("gemini-3.1-flash-image", "gemini-2.5-flash-image"):
                try:
                    result = client.models.generate_content(
                        model=model_name,
                        contents=f"{full_prompt} Variation seed {payload.seed}.",
                        config=types.GenerateContentConfig(
                            response_modalities=["IMAGE"],
                        ),
                    )
                    for candidate in getattr(result, "candidates", []) or []:
                        for part in getattr(candidate.content, "parts", []) or []:
                            inline = getattr(part, "inline_data", None)
                            if inline and getattr(inline, "data", None):
                                raw_bytes = inline.data
                                if isinstance(raw_bytes, bytes):
                                    b64 = base64.b64encode(raw_bytes).decode("utf-8")
                                else:
                                    b64 = str(raw_bytes)
                                mime = getattr(inline, "mime_type", None) or "image/png"
                                return {
                                    "mode": "gemini_flash_image",
                                    "model": model_name,
                                    "view_type": payload.view_type,
                                    "seed": payload.seed,
                                    "image_data_url": f"data:{mime};base64,{b64}",
                                    "fallback_url": None,
                                    "digest": digest[:12],
                                }
                except Exception:
                    continue
        except Exception:
            pass

    # 2. Server-side Generative AI Image Proxy (works globally on Render Free Tier with zero billing required)
    encoded_prompt = urllib.parse.quote(full_prompt[:420])
    numeric_seed = (int(digest[:8], 16) + payload.seed * 97) % 999999
    pollinations_url = (
        f"https://image.pollinations.ai/prompt/{encoded_prompt}"
        f"?width=1024&height=640&seed={numeric_seed}&nologo=true&model=flux"
    )

    try:
        async with httpx.AsyncClient(timeout=18.0, follow_redirects=True) as client:
            img_resp = await client.get(pollinations_url)
            if img_resp.status_code == 200 and img_resp.headers.get("content-type", "").startswith("image/"):
                b64 = base64.b64encode(img_resp.content).decode("utf-8")
                mime = img_resp.headers.get("content-type", "image/jpeg").split(";")[0]
                return {
                    "mode": "cloud_ai_diffusion",
                    "model": "Flux AI Visual Synthesizer",
                    "view_type": payload.view_type,
                    "seed": payload.seed,
                    "image_data_url": f"data:{mime};base64,{b64}",
                    "fallback_url": pollinations_url,
                    "digest": digest[:12],
                }
    except Exception:
        pass

    return {
        "mode": "direct_ai_stream",
        "model": "AI Visual Stream",
        "view_type": payload.view_type,
        "seed": payload.seed,
        "image_data_url": None,
        "fallback_url": pollinations_url,
        "digest": digest[:12],
    }
