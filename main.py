import os
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

OLLAMA_BASE_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_API_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_MODEL = "clara"

app = FastAPI(title="clara api", version="1.0")
http_client = httpx.AsyncClient(timeout=30.0)

class PromptReq(BaseModel):
    prompt: str

class ClaraRes(BaseModel):
    res: str
    model: str = OLLAMA_MODEL

@app.post("/api/clara/generate", response_model=ClaraRes)
async def generate_res(request: PromptReq):
    ollama_payload = {
        "model": "clara",
        "prompt": request.prompt,
        "stream": False,
        "options": {
            "temperature": 0.7,
            "top_p": 0.9
        }
    }
    try:
        ollama_res = await http_client.post(OLLAMA_API_URL, json=ollama_payload)
        ollama_res.raise_for_status()
        data = ollama_res.json()
        if 'response' in data:
            return ClaraRes(res=data['response'])
        else:
            raise HTTPException(status_code=500, detail="ollama returned unexpected format :<")
    except httpx.HTTPStatusError as exception:
        raise HTTPException(
            status_code=503,
            detail=f"ollama engine failed to respond :< : {exception.response.text}"
        )
    except httpx.RequestError as exception:
        raise HTTPException(
            status_code=503,
            detail="error :< (check if the ollama is running)"
        )

@app.get("/")
def health_check():
    return {"status": "ok", "service": "clara", "model": OLLAMA_MODEL}