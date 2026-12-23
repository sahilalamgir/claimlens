import pytest
from pydantic import ValidationError

from claimlens.schemas import Answer, PromptCandidate, Question, Verdict


def test_question_valid() -> None:
    q = Question(
        case_id="c1",
        question_id="q1",
        text="What was the diagnosis?",
        reference="Asthma",
        difficulty="easy",
    )
    assert q.case_id == "c1"
    assert q.reference == "Asthma"


def test_question_missing_reference_raises() -> None:
    with pytest.raises(ValidationError):
        Question.model_validate(
            {"case_id": "c1", "question_id": "q1", "text": "t", "difficulty": "easy"}
        )


def test_answer_rejects_negative_cost() -> None:
    with pytest.raises(ValidationError):
        Answer(question_id="q1", text="a", cost_usd=-0.01)


def test_answer_accepts_zero_cost() -> None:
    assert Answer(question_id="q1", text="a", cost_usd=0).cost_usd == 0


def test_verdict_passing_allows_empty_feedback() -> None:
    v = Verdict(accurate=True, complete=True, feedback="")
    assert v.feedback == ""


@pytest.mark.parametrize("feedback", ["", "   "])
@pytest.mark.parametrize("accurate, complete", [(False, True), (True, False), (False, False)])
def test_verdict_failing_requires_feedback(accurate: bool, complete: bool, feedback: str) -> None:
    with pytest.raises(ValidationError, match="feedback is required"):
        Verdict(accurate=accurate, complete=complete, feedback=feedback)


@pytest.mark.parametrize("score", [None, 0, 0.5, 1])
def test_prompt_candidate_accepts_valid_scores(score: float | None) -> None:
    assert PromptCandidate(id="p1", text="t", score=score).score == score


@pytest.mark.parametrize("score", [-0.1, 1.5])
def test_prompt_candidate_rejects_bad_scores(score: float) -> None:
    with pytest.raises(ValidationError):
        PromptCandidate(id="p1", text="t", score=score)


def test_prompt_candidate_parent_defaults_to_none() -> None:
    assert PromptCandidate(id="p1", text="t").parent_id is None
