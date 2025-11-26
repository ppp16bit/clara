import os
import httpx
import json
import hashlib
import re
from typing import List, Dict, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from uuid  import uuid4
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, VectorParams, Distance
from redis.asyncio import Redis

REDIS_URL = os.environ.get("REDIS_URL")
redis_client = Redis.from_url(REDIS_URL, decode_responses=True)

QDRANT_HOST = os.environ.get("QDRANT_HOST")
QDRANT_PORT_STR = os.environ.get("QDRANT_PORT")
if not QDRANT_HOST or not QDRANT_PORT_STR:
    raise ValueError("QDRANT_HOST or QDRANT_PORT not defined")
try:
    QDRANT_PORT = int(QDRANT_PORT_STR)
except ValueError:
    raise ValueError("QDRANT_PORT needs to be an int val")
qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST")
if not OLLAMA_BASE_URL:
    raise ValueError("OLLAMA_HOST not defined")

OLLAMA_API_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_EMBEDDING_API_URL = f"{OLLAMA_BASE_URL}/api/embeddings"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL")
COLLECTION_NAME = os.environ.get("COLLECTION_NAME")
VECTOR_DIMENSION = os.environ.get("VECTOR_DIMENSION")
_distance_env = os.environ.get("DISTANCE_METRIC").lower()
_DISTANCE_MAP = {
    "cosine": Distance.COSINE,
    "dot": Distance.DOT,
    "euclid": Distance.EUCLID,
    "euclidean": Distance.EUCLID,
}
DISTANCE_METRIC = _DISTANCE_MAP.get(_distance_env, Distance.COSINE)

app = FastAPI(title="clara api", version="1.0")
http_client = httpx.AsyncClient(timeout=30.0)

class PromptReq(BaseModel):
    prompt: str

class ClaraRes(BaseModel):
    response: str
    model: str = OLLAMA_MODEL
    
class TaskItem(BaseModel):
    title: str
    
class ClaraResTask(BaseModel):
    response: str
    model: str = OLLAMA_MODEL
    tasks: List[TaskItem] = []
    
class ClaraResTask(BaseModel):
    response: str
    model: str = OLLAMA_MODEL
    tasks: List[TaskItem] = []
    should_generate: bool = False

class KnowledgeItem(BaseModel):
    id: str | None = None
    text: str
    metadata: Dict[str, Any] = {}
    
class SearchRequest(BaseModel):
    query: str
    limit: int = 3

def get_cache_key(prefix: str, prompt: str) -> str:
    return f"{prefix}:{OLLAMA_MODEL}:{hashlib.sha256(prompt.encode()).hexdigest()}"

async def get_or_set_cache(key: str, builder):
    cached = await redis_client.get(key)
    if cached:
        return json.loads(cached)
    result = await builder()
    await redis_client.set(key, json.dumps(result), ex=3600)
    return result

def setup_qdrant_collection():
    try:
        cols = qdrant_client.get_collections().collections
        names = [c.name for c in cols]
    except Exception:
        names = []
    if COLLECTION_NAME not in names:
        qdrant_client.recreate_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=int(VECTOR_DIMENSION), distance=DISTANCE_METRIC)
        )

def extract_json_from_response(response_text: str):
    text = response_text.strip().strip('"')
    match = re.search(r'\{[^{}]*"tasks"[^{}]*\[[^\]]*\][^{}]*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception as expection:
            print(f"error: {expection}")
    match = re.search(r'\["[^"]*"(?:\s*,\s*"[^"]*")*\]', text, re.DOTALL)
    if match:
        try:
            tasks_array = json.loads(match.group())
            return {"tasks": tasks_array}
        except Exception as expection:
            print(f"error: {expection}")
            print(f"no valid JSON found in: {text}")
    return None

def check_should_generate(called: bool) -> ClaraResTask:
    if called:
        return ClaraResTask(
            response="generate_tasks called",
            should_generate=True,
            tasks=[]
        )

    return ClaraResTask(
        response="generate_tasks not called",
        should_generate=False,
        tasks=[]
    )

async def get_embedding(text: str) -> List[float]:
    cached = await redis_client.get(f"embedding:{text}")
    if cached:
        return json.loads(cached)
    payload = {"model": EMBEDDING_MODEL, "prompt": text}
    res = await http_client.post(OLLAMA_EMBEDDING_API_URL, json=payload)
    res.raise_for_status()
    data = res.json()
    embedding = data.get("embedding", [])
    if embedding:
        await redis_client.set(f"embedding:{text}", json.dumps(embedding), ex=86400)
    return embedding

async def index_knowledge(data_id: str | None, content_text: str, metadata: Dict[str, Any]):
    if not data_id:
        data_id = str(uuid4())
    vector = await get_embedding(content_text)
    if not vector:
        raise HTTPException(status_code=500, detail="embedding emtpy")
    point = PointStruct(
        id=data_id,
        vector=vector,
        payload={"text": content_text, **metadata}
    )
    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=[point],
        wait=True
    )
    return {"status": "success", "id": data_id}

async def search_knowledge(query: str, limit: int = 3):
    vector = await get_embedding(query)
    if not vector:
        raise HTTPException(status_code=500, detail="embedding empty")
    results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=vector,
        limit=limit
    )
    return [
        {
            "score": r.score,
            "id": r.id,
            "payload": r.payload
        }
        for r in results
    ]
    
async def build_context(user_prompt: str, limit: int = 5) -> str:
    embedding = await get_embedding(user_prompt)
    if not embedding:
        raise HTTPException(status_code=500, detail="embedding generate failed")
    search_results = qdrant_client.search(
        collection_name = COLLECTION_NAME,
        query_vector=embedding,
        limit=limit
    )
    retrieved_text = "\n".join(hit.payload.get("text", "") for hit in search_results)
    return retrieved_text

async def call_model(prompt: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "top_p": 1.0
        }
    }
    res = await http_client.post(OLLAMA_API_URL, json=payload)
    res.raise_for_status()
    data = res.json()
    return data.get("response", "")

@app.on_event("startup")
def startup_event():
    setup_qdrant_collection()

@app.post("/api/clara/index")
async def index_knowledge_endpoint(item: KnowledgeItem):
    return await index_knowledge(data_id=None, content_text=item.text, metadata=item.metadata)

@app.post("/api/clara/generate", response_model=ClaraRes)
async def generate_res(request: PromptReq):
    cache_key = get_cache_key("gen:", request.prompt)
    async def compute():
        context = await build_context(request.prompt)
        final_prompt = f"""
CONTEXT:
{context}
USER:
{request.prompt}
"""
        response_text = await call_model(final_prompt)
        return {"response": response_text, "model": OLLAMA_MODEL}
    result = await get_or_set_cache(cache_key, compute)
    return ClaraRes(**result)

@app.post("/api/clara/check_generate", response_model=ClaraResTask)
async def check_generate(request: PromptReq):
    text = request.prompt.lower()
    trigger_words = [
        "tarefa", "tarefas", "adicionar", "adiciona",
        "criar", "crie", "organizar", "organize",
        "planejar", "planeje", "lista", "listar",
        "comprar", "lavar", "fazer"
    ]
    should = any(w in text for w in trigger_words)
    result = check_should_generate(should)
    return result

@app.post("/api/clara/generate_tasks", response_model=ClaraResTask)
async def generate_task(request: PromptReq):
    cache_key = get_cache_key("tasks:", request.prompt)
    async def compute():
        context = await build_context(request.prompt)
        final_prompt = f"""
You are a friendly assistant.  
Your job is to extract tasks from the user's message.

Your response MUST follow this EXACT structure (no deviations):

1) First line: A short natural sentence to the user
2) Second line: A short finishing sentence
3) Third line: ONLY the JSON object below (nothing else)

The JSON MUST be exactly in this format:
{{"tasks": ["task 1", "task 2", "task 3"]}}

CRITICAL RULES:
- Extract tasks EXACTLY as written by the user
- Do NOT translate
- Do NOT add extra text after the JSON
- The JSON line must start with {{ and end with }}

USER MESSAGE:
{request.prompt}

CONTEXT:
{context}
"""
        response_text = await call_model(final_prompt)
        json_data = extract_json_from_response(response_text)
        if json_data and "tasks" in json_data:
            task_list = json_data["tasks"]
        else:
            task_list = []
        task_objects = [TaskItem(title=t).dict() for t in task_list]
        return {
            "response": response_text,
            "model": OLLAMA_MODEL,
            "tasks": task_objects
            }
    result = await get_or_set_cache(cache_key, compute)
    return ClaraResTask(**result)
        
@app.post("/api/clara/search")
async def search_endpoint(req: SearchRequest):
    matches = await search_knowledge(req.query, req.limit)
    return {"matches": matches}

@app.get("/")
def health_check():
    return {"status": "ok", "service": "clara", "model": OLLAMA_MODEL}