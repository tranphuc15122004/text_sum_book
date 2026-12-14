from pydantic import BaseModel

class SummarizationRequest(BaseModel):
    text: str
    requirement: str| None = None
    style: str|None = None
    persona: str|None = None

class SummarizationResult(BaseModel):
    summary: str
