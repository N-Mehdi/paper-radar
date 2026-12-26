"""Question answering graph (LangGraph).

rewrite -> retrieve -> grade -> answer
   ^                     |
   +---- no paper, once -+--> no_answer when the second search finds nothing either

The model never sees more than the search results, and an answer is returned only when it
cites at least one of the papers judged relevant. Steps and model calls are traced by
LangSmith when LANGSMITH_TRACING is true.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import traceable

from paper_radar.rag import citations, prompts
from paper_radar.rag.llm import (
    MAX_TOKENS,
    ChatModel,
    LLMOutputError,
    Message,
    Reply,
    parse_json,
)
from paper_radar.rag.sources import Filters, Source

NO_ANSWER = "aucun article pertinent trouvé"
CANDIDATES = 10
# Relevant papers given to the answer step.
MAX_SOURCES = 5
MAX_SEARCHES = 2
MAX_QUERY_CHARS = 300
DEFAULT_LANGUAGE = "English"
LANGUAGE = re.compile(r"[^\W\d_]+(?:[ -][^\W\d_]+){0,2}")
JSON_ATTEMPTS = 2
# Longest answers, reasoning included. Small, because they count in the tokens per minute.
REWRITE_TOKENS = 500
GRADE_TOKENS = 700
ANSWER_ATTEMPTS = 2

MARKER = re.compile(rf"\s*\[?{prompts.NOT_FOUND}\]?\.?")

Retriever = Callable[[str, Filters, int], list[Source]]


class State(TypedDict, total=False):
    question: str
    # Language of the question, named by the rewrite step.
    language: str
    filters: Filters
    # One query per search, in order.
    queries: list[str]
    candidates: list[Source]
    # Identifiers of every search, for the evaluation.
    seen: list[str]
    relevant: list[Source]
    found: bool
    answer: str
    cited: list[Source]
    unknown_citations: list[str]
    model: str
    llm_calls: int
    waited_seconds: float


def trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {"messages": inputs["messages"]}


def trace_outputs(reply: Reply | None) -> dict[str, Any]:
    if reply is None:
        # The call raised: the trace holds the error.
        return {}
    return {
        "messages": [{"role": "assistant", "content": reply.text}],
        "model": reply.model,
        "waited_seconds": reply.waited_seconds,
        "usage_metadata": {
            "input_tokens": reply.prompt_tokens,
            "output_tokens": reply.completion_tokens,
            "total_tokens": reply.prompt_tokens + reply.completion_tokens,
        },
    }


@traceable(run_type="llm", name="chat", process_inputs=trace_inputs, process_outputs=trace_outputs)
def call(
    model: ChatModel,
    messages: list[Message],
    json_output: bool = False,
    max_tokens: int = MAX_TOKENS,
) -> Reply:
    return model.complete(messages, json_output=json_output, max_tokens=max_tokens)


class Usage:
    """Calls of one step, added to the state."""

    def __init__(self, state: State) -> None:
        self.calls = state.get("llm_calls", 0)
        self.waited = state.get("waited_seconds", 0.0)
        self.model = state.get("model", "")

    def add(self, reply: Reply) -> None:
        self.calls += 1
        self.waited += reply.waited_seconds
        self.model = reply.model or self.model

    def values(self) -> dict[str, Any]:
        return {"llm_calls": self.calls, "waited_seconds": self.waited, "model": self.model}


def call_json(
    model: ChatModel,
    messages: list[Message],
    read: Callable[[dict[str, Any]], Any],
    on_reply: Callable[[Reply], None],
    max_tokens: int,
) -> Any:
    """Value read from a JSON answer. An unusable answer is asked once more with twice the
    tokens, since it is often a cut one."""
    for attempt in range(1, JSON_ATTEMPTS + 1):
        try:
            reply = call(model, messages, json_output=True, max_tokens=attempt * max_tokens)
            on_reply(reply)
            return read(parse_json(reply.text))
        except LLMOutputError:
            if attempt == JSON_ATTEMPTS:
                raise
    raise LLMOutputError("no usable answer")


def read_query(body: dict[str, Any]) -> tuple[str, str]:
    """(query, language of the question)."""
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        raise LLMOutputError("the answer has no query")
    # The name goes into the next prompt: anything but a few words is ignored.
    language = str(body.get("language") or "").strip()
    if LANGUAGE.fullmatch(language) is None:
        language = DEFAULT_LANGUAGE
    return " ".join(query.split())[:MAX_QUERY_CHARS], language


def read_relevant(body: dict[str, Any]) -> list[str]:
    values = body.get("relevant")
    if not isinstance(values, list):
        raise LLMOutputError("the answer has no list of relevant papers")
    found = []
    for value in values:
        ids = citations.identifiers(str(value).strip().strip("[]"))
        if ids is not None:
            found.extend(ids)
    return found


def build_graph(model: ChatModel, retriever: Retriever) -> Any:
    def rewrite(state: State) -> dict[str, Any]:
        usage = Usage(state)
        tried = state.get("queries", [])
        messages = prompts.rewrite(state["question"], tried)
        query, language = call_json(model, messages, read_query, usage.add, REWRITE_TOKENS)
        return {"queries": [*tried, query], "language": language, **usage.values()}

    def retrieve(state: State) -> dict[str, Any]:
        found = retriever(state["queries"][-1], state.get("filters") or Filters(), CANDIDATES)
        seen = list(state.get("seen", []))
        # Papers already judged not relevant are not judged again.
        fresh = []
        for paper in found:
            if paper.arxiv_id not in seen:
                seen.append(paper.arxiv_id)
                fresh.append(paper)
        return {"candidates": fresh, "seen": seen}

    def grade(state: State) -> dict[str, Any]:
        papers = state["candidates"]
        if not papers:
            return {"relevant": []}
        usage = Usage(state)
        ids = call_json(
            model, prompts.grade(state["question"], papers), read_relevant, usage.add, GRADE_TOKENS
        )
        by_id = {}
        for paper in papers:
            by_id[paper.arxiv_id.lower()] = paper
        relevant = []
        for arxiv_id in ids:
            paper = by_id.pop(arxiv_id.lower(), None)
            if paper is not None:
                relevant.append(paper)
        return {"relevant": relevant[:MAX_SOURCES], **usage.values()}

    def after_grade(state: State) -> str:
        if state["relevant"]:
            return "answer"
        if len(state["queries"]) < MAX_SEARCHES:
            return "rewrite"
        return "no_answer"

    def answer(state: State) -> dict[str, Any]:
        usage = Usage(state)
        papers = state["relevant"]
        allowed = []
        by_id = {}
        for paper in papers:
            allowed.append(paper.arxiv_id)
            by_id[paper.arxiv_id] = paper
        messages = prompts.answer(state["question"], state["language"], papers)
        unknown: list[str] = []
        for _ in range(ANSWER_ATTEMPTS):
            reply = call(model, messages)
            usage.add(reply)
            if reply.text.lstrip("[*`\"' ").startswith(prompts.NOT_FOUND):
                break
            # Small models sometimes add the marker after a real answer.
            text = MARKER.sub("", reply.text)
            text, valid, unknown = citations.check(text, allowed)
            if valid:
                cited = []
                for arxiv_id in valid:
                    cited.append(by_id[arxiv_id])
                return {
                    "found": True,
                    "answer": text,
                    "cited": cited,
                    "unknown_citations": unknown,
                    **usage.values(),
                }
            messages = [
                *messages,
                {"role": "assistant", "content": reply.text},
                {"role": "user", "content": prompts.CITE},
            ]
        return {**no_answer(state), "unknown_citations": unknown, **usage.values()}

    def no_answer(state: State) -> dict[str, Any]:
        return {"found": False, "answer": NO_ANSWER, "cited": [], "unknown_citations": []}

    graph = StateGraph(State)
    graph.add_node("rewrite", rewrite)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade", grade)
    graph.add_node("answer", answer)
    graph.add_node("no_answer", no_answer)
    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["answer", "rewrite", "no_answer"])
    graph.add_edge("answer", END)
    graph.add_edge("no_answer", END)
    return graph.compile(name="paper_radar_ask")


def ask(graph: Any, question: str, filters: Filters | None = None) -> State:
    return graph.invoke({"question": question, "filters": filters or Filters()})
