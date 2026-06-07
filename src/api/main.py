from fastapi import FastAPI
from src.api.schemas import QueryRequest, QueryResponse, Source

from src.rag.embeddings.embedder import Embedder
from src.rag.retrieval.vector_store import VectorStore
from src.rag.generation.llm import LocalLLM
from src.rag.generation.rag_chain import RAGChain
from fastapi.responses import StreamingResponse
import json
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
embedder = Embedder()
vector_store = VectorStore()
llm = LocalLLM(model="llama3:latest")

rag = RAGChain(embedder, vector_store, llm)


@app.get("/")
def home():
    return {"status": "RAG API running"}


@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):

    result = rag.generate(request.query)

    return result

@app.post("/stream")
def stream_query(request: QueryRequest):

    query = request.query

    def event_generator():

        # Step 1: Retrieve
        chunks = rag.retrieve(query)

        # Step 2: Build prompt
        prompt = rag.build_prompt(query, chunks)

        # Step 3: Stream from LLM
        for token in rag.llm.stream(prompt):
            yield f"data: {json.dumps({'token': token})}\n\n"

        # Final event (sources)
        sources = [
            {
                "page": c.payload.get("page"),
                "text": c.payload["text"][:150]
            }
            for c in chunks
        ]

        yield f"data: {json.dumps({'done': True, 'sources': sources})}\n\n"


    return StreamingResponse(event_generator(), media_type="text/event-stream")