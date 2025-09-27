"""FastAPI application for the MOSDAC AI Help Bot API."""
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Dict, Any, Optional
import logging
import uvicorn
import json
from pathlib import Path

from .schemas import (
    SearchRequest,
    SearchResponse,
    SearchResult,
    IntentType,
    ErrorResponse
)
from src.vector_search import search, initialize_retrieval
from src.nlp.enhanced_intent_classifier import MOSDACIntentClassifier
from llm.llm_client import LLMClient

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Answer post-processing utilities ---
import re

def _sanitize_answer(text: str) -> str:
    """Clean up repetition and normalize whitespace while preserving Markdown headings.

    - Keeps section headings (lines starting with '#').
    - Deduplicates repeating sentences while preserving order.
    - Collapses extra whitespace.
    - Limits total sentences to a reasonable length for readability.
    """
    if not text:
        return text

    lines = text.splitlines()
    cleaned_lines = []
    seen_sentences = set()

    sentence_split = re.compile(r"(?<=[.!?])\s+")

    for line in lines:
        if line.strip().startswith('#'):
            # Always keep headings as-is, but collapse trailing spaces
            cleaned_lines.append(line.rstrip())
            continue

        # Split non-heading lines into sentences and dedupe
        sentences = sentence_split.split(line.strip()) if line.strip() else []
        kept = []
        for s in sentences:
            s_norm = re.sub(r"\s+", " ", s).strip()
            if not s_norm:
                continue
            key = s_norm.lower()
            if key in seen_sentences:
                continue
            seen_sentences.add(key)
            kept.append(s_norm)
            # Hard cap to avoid very long sections
            if len(seen_sentences) > 60:
                break
        if kept:
            cleaned_lines.append(" ".join(kept))

    # Collapse multiple blank lines
    result = []
    blank = 0
    for l in cleaned_lines:
        if l.strip() == "":
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        result.append(l)

    return "\n".join(result).strip()

# Initialize FastAPI app
app = FastAPI(
    title="MOSDAC AI Help Bot API",
    description="API for the MOSDAC AI Help Bot with advanced retrieval and NLP capabilities",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For development only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize components
intent_classifier = None
llm_client = None

@app.on_event("startup")
async def startup_event():
    """Initialize components when the application starts."""
    global intent_classifier, llm_client
    try:
        # Defer retrieval initialization to first request to avoid boot-time failures
        logger.info("Deferring retrieval initialization to first request...")
        
        logger.info("Initializing intent classifier...")
        intent_classifier = MOSDACIntentClassifier()
        
        logger.info("Initializing LLM client...")
        try:
            llm_client = LLMClient()
            logger.info("LLM client initialized")
        except Exception as llm_err:
            logger.warning(f"LLM initialization failed, will use fallback responses. Details: {llm_err}")
        
        logger.info("API startup complete")
    except Exception as e:
        logger.error(f"Failed to initialize API: {str(e)}")
        raise

@app.post("/search", response_model=SearchResponse, responses={
    200: {"model": SearchResponse},
    400: {"model": ErrorResponse},
    500: {"model": ErrorResponse}
})
async def search_endpoint(request: SearchRequest):
    """
    Search the MOSDAC knowledge base with natural language queries.
    
    - **query**: The search query string
    - **top_k**: Number of results to return (default: 5)
    - **filters**: Optional filters to apply to the search
    """
    try:
        # Classify the query intent
        intent_result = intent_classifier.predict_intent(request.query)
        
        # Perform the search
        search_results = search(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters or {}
        )
        
        # Format the response
        response = SearchResponse(
            query=request.query,
            processed_query=search_results[0].get('metadata', {}).get('processed_query', request.query) if search_results else request.query,
            intent=IntentType(intent_result['intent']),
            confidence=float(intent_result['confidence']),
            results=[
                SearchResult(
                    text=result['text'],
                    score=result['score'],
                    metadata=result.get('metadata', {}),
                    intent=IntentType(intent_result['intent']),
                    confidence=float(intent_result['confidence'])
                )
                for result in search_results
            ],
            metadata={
                'intent_explanation': intent_result.get('explanation', ''),
                'search_metrics': {
                    'total_results': len(search_results)
                }
            }
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Search failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Search failed", "details": str(e)}
        )

@app.post("/answer")
async def answer_endpoint(request: SearchRequest):
    """End-to-end answer generation using hybrid retrieval and LLM (with fallback)."""
    try:
        # Classify intent
        intent_result = intent_classifier.predict_intent(request.query)

        # Retrieve documents
        search_results = search(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters or {}
        )

        # Prepare context (allow empty); take top 3 non-empty contexts
        contexts = [r.get("text", "") for r in search_results]
        contexts = [c for c in contexts if c.strip()][:min(request.top_k, 3)]

        # Normalize intent -> template key for LLM
        raw_intent = intent_result['intent']
        if hasattr(raw_intent, 'value'):
            raw_intent = raw_intent.value
        raw_intent_str = str(raw_intent).lower()
        if 'data' in raw_intent_str and 'access' in raw_intent_str:
            llm_intent_key = 'data_access'
        elif 'tech' in raw_intent_str:
            llm_intent_key = 'technical'
        else:
            llm_intent_key = 'information'

        # Generate answer via LLM first; fallback only if it fails
        answer_text = None
        if llm_client is not None:
            try:
                llm_resp = llm_client.generate_response(request.query, contexts, query_type=llm_intent_key)
                if isinstance(llm_resp, dict):
                    answer_text = llm_resp.get('text')
                else:
                    answer_text = getattr(llm_resp, 'text', None)
            except Exception as llm_e:
                logger.warning(f"LLM generation failed, using fallback. Details: {llm_e}")

        if not answer_text:
            # Fallback: provide a structured Markdown answer using retrieved contexts
            joined = "\n\n".join(contexts) if contexts else "No high-confidence passages were retrieved."
            if llm_intent_key == 'data_access':
                answer_text = (
                    "## Answer\n"
                    "Here is a concise overview derived from the retrieved content.\n\n"
                    "## Step-by-step\n"
                    f"1. Review the relevant instructions below.\n\n"
                    "## Requirements\n"
                    "- Registration or appropriate credentials may be required.\n\n"
                    "## Context excerpts\n"
                    f"{joined}"
                )
            elif llm_intent_key == 'technical':
                answer_text = (
                    "## Answer\n"
                    "Technical details compiled from retrieved passages.\n\n"
                    "## Specifications\n"
                    "- See context excerpts for exact values and notes.\n\n"
                    "## Notes\n"
                    "- This is a fallback summary without model generation.\n\n"
                    "## Context excerpts\n"
                    f"{joined}"
                )
            else:
                answer_text = (
                    "## Answer\n"
                    "Summary compiled from the retrieved content.\n\n"
                    "## Key points\n"
                    "- Refer to the context excerpts below.\n\n"
                    "## Context excerpts\n"
                    f"{joined}"
                )

        # Final cleanup of the answer to remove repeated sentences/phrases
        answer_text = _sanitize_answer(answer_text)

        # Extract citations/sources if available
        sources = []
        for r in search_results:
            meta = r.get('metadata', {})
            nested = meta.get('metadata', {}) if isinstance(meta, dict) else {}
            src = nested.get('source_url') or nested.get('url') or meta.get('id') or r.get('id')
            if src:
                sources.append(src)

        return {
            "answer": answer_text,
            "intent": intent_result['intent'],
            "confidence": float(intent_result['confidence']),
            "sources": sources[:2],
            "search": {
                "query": request.query,
                "processed_query": search_results[0].get('metadata', {}).get('processed_query', request.query) if search_results else request.query,
                "results": search_results
            }
        }

    except Exception as e:
        logger.error(f"Answer generation failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Answer generation failed", "details": str(e)}
        )

@app.get("/kg/triples")
async def kg_triples():
    """Return simple KG triples from data/kg.json (for MVP)."""
    try:
        kg_path = Path("data") / "kg.json"
        if not kg_path.exists():
            return {"triples": []}
        with kg_path.open("r", encoding="utf-8") as f:
            triples = json.load(f)
        return {"triples": triples}
    except Exception as e:
        logger.error(f"Failed to load KG triples: {e}")
        raise HTTPException(status_code=500, detail={"error": "KG load failed", "details": str(e)})

@app.get("/kg/search")
async def kg_search(entity: Optional[str] = None):
    """Simple KG search by entity (subject or object contains the term)."""
    try:
        kg_path = Path("data") / "kg.json"
        if not kg_path.exists():
            return {"results": []}
        with kg_path.open("r", encoding="utf-8") as f:
            triples = json.load(f)
        if not entity:
            return {"results": triples}
        term = entity.lower()
        results = [t for t in triples if term in t.get('subject','').lower() or term in t.get('object','').lower()]
        return {"results": results}
    except Exception as e:
        logger.error(f"Failed to search KG: {e}")
        raise HTTPException(status_code=500, detail={"error": "KG search failed", "details": str(e)})

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
