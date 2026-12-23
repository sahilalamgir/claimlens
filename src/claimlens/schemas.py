from typing import Self

from pydantic import BaseModel, Field, model_validator


class Question(BaseModel):
    case_id: str
    question_id: str
    text: str
    reference: str
    difficulty: str


class Answer(BaseModel):
    question_id: str
    text: str
    cost_usd: float = Field(ge=0)


class Verdict(BaseModel):
    accurate: bool
    complete: bool
    feedback: str

    @model_validator(mode="after")
    def feedback_required_when_failing(self) -> Self:
        if not (self.accurate and self.complete) and not self.feedback.strip():
            raise ValueError("feedback is required when a check fails")
        return self


class PromptCandidate(BaseModel):
    id: str
    text: str
    parent_id: str | None = None
    score: float | None = Field(default=None, ge=0, le=1)
