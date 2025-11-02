from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import sys
from dotenv import load_dotenv
from clinical_assistant import ClinicalAIAssistant

# Load environment variables from .env file
load_dotenv()

app = FastAPI(
    title="Clinical AI Assistant",
    description="RAG-based AI Assistant for Clinical Research using Groq LLM",
    version="1.0.0"
)

# Initialize templates
templates = Jinja2Templates(directory="templates")

# Initialize Clinical AI Assistant
assistant = None

def initialize_assistant():
    """Initialize the Clinical AI Assistant with Groq API"""
    global assistant

    # Get API key from environment
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        print("\n" + "="*60, flush=True)
        print("WARNING: GROQ_API_KEY not set!", flush=True)
        print("="*60, flush=True)
        print("\nThe Clinical AI Assistant requires a Groq API key.", flush=True)
        print("Please set the environment variable:", flush=True)
        print("  export GROQ_API_KEY='your-api-key-here'", flush=True)
        print("\nGet a free API key at: https://console.groq.com", flush=True)
        print("\nLoading data anyway (queries will require API key)...", flush=True)
        print("="*60 + "\n", flush=True)

    try:
        assistant = ClinicalAIAssistant(groq_api_key=api_key)

        # Initialize knowledge base
        assistant.initialize_knowledge_base(
            trials_csv="data/clinical_trials.csv",
            papers_dir="data/research_papers"
        )

        print("[OK] Clinical AI Assistant initialized successfully!", flush=True)
        if not api_key:
            print("[WARNING] Note: API key not set - queries will fail until key is configured", flush=True)
        return True

    except Exception as e:
        print(f"Error initializing assistant: {e}", flush=True)
        import traceback
        traceback.print_exc()
        return False


# Pydantic models
class QueryRequest(BaseModel):
    question: str
    n_results: Optional[int] = 5


class QueryResponse(BaseModel):
    question: str
    answer: str
    trials_found: int
    papers_found: int


@app.on_event("startup")
async def startup_event():
    """Initialize assistant on startup"""
    initialize_assistant()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Render the main web interface"""
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "api_configured": assistant is not None}
    )


@app.post("/api/query", response_model=QueryResponse)
async def query_assistant(query_request: QueryRequest):
    """
    Query the Clinical AI Assistant
    
    Args:
        query_request: Contains the natural language question
        
    Returns:
        AI-generated response with source information
    """
    if assistant is None:
        raise HTTPException(
            status_code=503,
            detail="Clinical AI Assistant not initialized. Please configure GROQ_API_KEY."
        )
    
    try:
        result = assistant.query(
            query_request.question,
            n_results=query_request.n_results
        )
        
        return QueryResponse(
            question=result['question'],
            answer=result['answer'],
            trials_found=result['trials_found'],
            papers_found=result['papers_found']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/sample-queries")
async def get_sample_queries():
    """Get list of sample queries to test the system"""
    return {
        "queries": [
            "What are the best predictive algorithms for heart attack detection?",
            "How does an SVM compare with KNN for heart-disease classification?",
            "What role does fog or edge computing play in real-time cardiac prediction?",
            "What IoT frameworks enhance knee-surgery outcomes?",
            "Which studies analyze Long COVID through big-data analytics?",
            "What deep-learning models could accelerate COVID-19 research in Bangladesh?",
            "List all diabetes studies in USA and India",
            "What is the role of machine learning in diabetes management?",
            "How can AI help in knee abnormality detection?",
            "What are the latest treatments for Long COVID syndrome?"
        ]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if assistant and assistant.knowledge_loaded else "not_ready",
        "assistant_initialized": assistant is not None,
        "knowledge_base_loaded": assistant.knowledge_loaded if assistant else False,
        "model": assistant.model_name if assistant else None
    }


@app.get("/api/stats")
async def get_stats():
    """Get statistics about the knowledge base"""
    if assistant is None:
        raise HTTPException(status_code=503, detail="Assistant not initialized")
    
    trials_count = 0
    papers_count = 0
    
    try:
        if assistant.trials_collection:
            trials_count = assistant.trials_collection.count()
        if assistant.papers_collection:
            papers_count = assistant.papers_collection.count()
    except:
        pass
    
    return {
        "clinical_trials": trials_count,
        "research_papers": papers_count,
        "embedding_model": "all-MiniLM-L6-v2",
        "llm_model": assistant.model_name if assistant else None
    }


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("Starting Clinical AI Assistant Server")
    print("="*60 + "\n")
    
    # Check for API key before starting
    if not os.getenv("GROQ_API_KEY"):
        print("ERROR: GROQ_API_KEY environment variable not set!")
        print("\nPlease set your Groq API key before starting:")
        print("  export GROQ_API_KEY='your-api-key-here'")
        print("\nGet a free API key at: https://console.groq.com")
        sys.exit(1)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
