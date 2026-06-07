from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import QueryRequest
from src.services.rag_service import RAGService

from src.rag.embeddings.embedder import Embedder
from src.rag.retrieval.vector_store import VectorStore
from src.rag.generation.llm import LocalLLM
from src.rag.generation.rag_chain import RAGChain
from fastapi.responses import StreamingResponse
import json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- build pipeline ---
embedder = Embedder()
vector_store = VectorStore()
llm = LocalLLM()

rag_chain = RAGChain(embedder, vector_store, llm)

service = RAGService(rag_chain)


@app.post("/query")
def query(request: QueryRequest):
    return service.query(request.query)


@app.post("/stream")
def stream(request: QueryRequest):

    def event_generator():

        chunks = service.rag_chain._prepare_chunks(request.query)

        for token in service.stream(request.query):
            yield f"data: {json.dumps({'token': token})}\n\n"

        payload = {
            "done": True,
            "sources": [
                {
                    "page": c.payload.get("page"),
                    "text": c.payload["text"][:120]
                }
                for c in chunks
            ]
        }

        yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")