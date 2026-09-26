from src.api.chain import build_context, build_messages, generate_answer
from src.common.models import RankedResult
from tests.fakes import FakeChatModel


def _ranked(citation: str, content: str, score: float) -> RankedResult:
    return RankedResult(id=citation, content=content, metadata={}, relevance_score=score, citation=citation)


def test_build_context_renders_citation_and_content_for_each_result():
    results = [_ranked("12 CFR 1002.9", "Notice must be sent within 30 days.", 0.95)]
    context = build_context(results)
    assert "12 CFR 1002.9" in context
    assert "Notice must be sent within 30 days." in context


def test_build_context_states_missing_context_when_empty():
    context = build_context([])
    assert "no" in context.lower() and "context" in context.lower()


def test_build_messages_includes_system_prompt_and_question():
    messages = build_messages("What is Regulation B?", "some context")
    roles = [m[0] for m in messages]
    assert roles == ["system", "human"]
    assert "What is Regulation B?" in messages[1][1]
    assert "some context" in messages[1][1]


def test_generate_answer_invokes_llm_with_built_messages_and_returns_content():
    captured = {}

    def responder(messages):
        captured["messages"] = messages
        return "Regulation B requires a written notice."

    llm = FakeChatModel(responder=responder)
    results = [_ranked("12 CFR 1002.9", "Notice must be sent within 30 days.", 0.95)]

    answer = generate_answer(llm, "What is Regulation B?", results)

    assert answer == "Regulation B requires a written notice."
    assert len(captured["messages"]) == 2


def test_generate_answer_with_no_results_still_produces_an_honest_answer():
    llm = FakeChatModel(canned_response="The regulatory context is missing for this question.")
    answer = generate_answer(llm, "What is the capital of France?", [])
    assert "missing" in answer.lower()


def test_generate_answer_returns_plain_text_when_the_model_replies_in_content_blocks():
    # Newer Gemini models (e.g. gemini-3.8-flash) return message content as a
    # list of blocks, including an opaque "signature" block field, rather
    # than a plain string. QueryResponse.answer is a str, so the chain must
    # flatten this to text or the API crashes after a successful model call.
    blocks = [
        {"type": "text", "text": "Regulation B implements the ECOA. "},
        {"type": "text", "text": "See 12 CFR 1002.1.", "extras": {"signature": "opaque"}},
    ]
    llm = FakeChatModel(responder=lambda messages: blocks)

    answer = generate_answer(llm, "What does Regulation B implement?", [])

    assert answer == "Regulation B implements the ECOA. See 12 CFR 1002.1."
