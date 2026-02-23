from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.agent import build_agent

app = FastAPI(title="LangChain FastAPI Tool Agent", version="1.0.0")
agent = build_agent()

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)

class ChatResponse(BaseModel):
    response: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    result = agent.invoke({"input": req.message})
    return {"response": result["output"]}