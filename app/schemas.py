from pydantic import BaseModel, Field
from typing import List

class PredictResponse(BaseModel):
    predicted_class: int = Field(..., ge=0, le=9)
    probabilities: List[float] = Field(..., min_length=10, max_length=10)


