import pytest
from PIL import Image

from lmms_eval_tasks.charxiv.utils import charxiv_reasoning_doc_to_messages_cot


@pytest.mark.parametrize(
    ("answer_type", "question_source", "answer", "expected"),
    [
        (1, 3, "blue", "grounded to some text"),
        (2, 1, "increasing", "conform to one of the options"),
        (3, 2, "10", "grounded to a number"),
        (4, 1, "12", "an exact integer"),
        (4, 3, "1.25", "a number with 2 decimal places"),
    ],
)
def test_reasoning_instruction_follows_answer_type(answer_type, question_source, answer, expected):
    doc = {
        "image": Image.new("RGB", (1, 1)),
        "reasoning_q": "What does the chart show?",
        "reasoning_q_source": question_source,
        "reasoning_a_type": answer_type,
        "reasoning_a": answer,
    }

    messages = charxiv_reasoning_doc_to_messages_cot(doc)
    text = next(item["text"] for item in messages[-1]["content"] if item["type"] == "text")
    assert expected in text
