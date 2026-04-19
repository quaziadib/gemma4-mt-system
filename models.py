from pydantic import BaseModel, Field


class TranslationRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    source_language: str = Field(..., min_length=2, max_length=50)
    target_language: str = Field(..., min_length=2, max_length=50)

class TranslationResponse(BaseModel):
    original_text: str
    translated_text: str
    source_language: str
    target_language: str

class BatchTranslationRequest(BaseModel):
    requests: list[TranslationRequest] = Field(..., min_length=1, max_length=32)


class BatchTranslationResponse(BaseModel):
    results: list[TranslationResponse]


class HealthResponse(BaseModel):
    status: str
    vllm_reachable: bool
    model: str
