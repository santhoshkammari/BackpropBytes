"""Serve the tiny GPT over HTTP, streaming tokens as server-sent events.

    uvicorn serve:app --port 8000
    curl -N -X POST localhost:8000/generate -H 'content-type: application/json' \\
         -d '{"prompt": "ROMEO:", "max_tokens": 60}'
"""
import json
import os

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from sample import filter_logits, load

CHECKPOINT = os.environ.get("CKPT", "results/gpt.pt")
app = FastAPI()
_state = {}


def get_model():
    if "model" not in _state:
        _state["model"], _state["tok"] = load(CHECKPOINT)
    return _state["model"], _state["tok"]


class Request(BaseModel):
    prompt: str = "ROMEO:"
    max_tokens: int = 80
    temperature: float = 0.8
    top_k: int | None = None
    top_p: float | None = 0.95


def token_stream(req: Request):
    model, tok = get_model()
    model.reset_cache()
    idx = torch.tensor([tok.encode(req.prompt)])
    max_tokens = min(req.max_tokens, model.block_size - idx.size(1))
    with torch.no_grad():
        out = model(idx, use_cache=True)
        for _ in range(max_tokens):
            logits = filter_logits(out[0, -1].clone(), req.temperature, req.top_k, req.top_p)
            nxt = torch.multinomial(logits.softmax(-1), 1)
            piece = tok.decode([nxt.item()])
            yield {"token": piece}
            out = model(nxt[None], use_cache=True)
    yield {"done": True}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate")
def generate(req: Request):
    def sse():
        for event in token_stream(req):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")
