"""Starter server: stream generated tokens as server-sent events."""
import json
import os

import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()


class Request(BaseModel):
    prompt: str = "ROMEO:"
    max_tokens: int = 80
    temperature: float = 0.8
    top_k: int | None = None
    top_p: float | None = 0.95


def token_stream(req: Request):
    """Yield {"token": piece} dicts, then {"done": True}. Use the KV cache."""
    # TODO: load the checkpoint once, encode the prompt, loop:
    #       forward (prefill once, then one token), temperature/top-k/top-p, sample, decode
    raise NotImplementedError


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/generate")
def generate(req: Request):
    def sse():
        # TODO: format each event as "data: <json>\\n\\n" and return [DONE] at the end
        raise NotImplementedError

    return StreamingResponse(sse(), media_type="text/event-stream")
