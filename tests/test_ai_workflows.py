from __future__ import annotations

import asyncio
import logging
from collections import deque

import pytest
from langchain_core.messages import AIMessage

from ai_autonomous import ResponseMode, ResponseState
from ai_workflows import (
    AIResponseWorkflow,
    AnswerDecision,
    ContextBundle,
    PolicyRules,
    TimeoutRequest,
)


class ScriptedRunnable:
    def __init__(self, outputs=()):
        self.outputs = deque(outputs)
        self.inputs = []

    async def ainvoke(self, value):
        self.inputs.append(value)
        if not self.outputs:
            raise AssertionError("Unexpected model invocation")
        output = self.outputs.popleft()
        if isinstance(output, Exception):
            raise output
        return output


class HangingRunnable:
    async def ainvoke(self, value):
        await asyncio.Event().wait()


class ScriptedModel:
    def __init__(self, *, responses, donations=()):
        self.response = ScriptedRunnable(responses)
        self.donation = ScriptedRunnable(donations)

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self.response

    def with_structured_output(self, schema, **kwargs):
        if schema is AnswerDecision:
            return self.donation
        raise AssertionError(f"Unexpected schema: {schema}")


def answer_message(reply: str, timeout: dict | None = None) -> AIMessage:
    args = {"reply": reply, "timeout": timeout}
    return AIMessage(
        content="",
        tool_calls=[{"name": "AnswerDecision", "args": args, "id": "answer-1", "type": "tool_call"}],
    )


def wiki_message(*pages: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "wiki_read_page", "args": {"pages": list(pages)}, "id": "wiki-1", "type": "tool_call"}
        ],
    )


async def timely_response(state, candidate):
    return state.model_copy(update={"checked_chat_revision": state.trigger_chat_revision})


def make_workflow(
    model,
    *,
    wiki_reader=lambda pages: "wiki content",
    badges=None,
    system_prompt_factory=lambda mode: "SYSTEM PERSONA",
    autonomous_reviewer=timely_response,
):
    policy = PolicyRules(["запретка"])

    def context_factory(request):
        return ContextBundle(
            kind=request.get("kind", "chat"),
            username="viewer",
            question="СЕКРЕТНЫЙ ВОПРОС",
            badges=badges or [],
            recent_user_messages=["СЕКРЕТНОЕ СООБЩЕНИЕ"],
            recent_chat="СЕКРЕТНЫЙ ЧАТ",
            summaries="СЕКРЕТНОЕ ДОСЬЕ",
            wiki_index="lore — СЕКРЕТНЫЙ ИНДЕКС",
        )

    return AIResponseWorkflow(
        model=model,
        system_prompt_factory=system_prompt_factory,
        context_factory=context_factory,
        wiki_reader=wiki_reader,
        policy=policy,
        autonomous_reviewer=autonomous_reviewer,
        max_tool_rounds=4,
        max_wiki_rounds=2,
        max_wiki_pages=6,
    )


@pytest.mark.asyncio
async def test_model_can_read_only_the_requested_number_of_wiki_pages():
    seen_pages = []

    def read_pages(pages):
        seen_pages.append(pages)
        return "прочитанный лор"

    model = ScriptedModel(
        responses=[wiki_message("one", "two", "three", "four"), answer_message("ответ с лором")],
    )
    workflow = make_workflow(model, wiki_reader=read_pages)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert response.text == "ответ с лором"
    assert seen_pages == [["one", "two", "three"]]
    assert response.used_wiki_pages == ["one", "two", "three"]


@pytest.mark.asyncio
async def test_wiki_round_and_total_page_limits_are_enforced():
    seen_pages = []

    def read_pages(pages):
        seen_pages.append(pages)
        return "лор"

    model = ScriptedModel(
        responses=[
            wiki_message("1", "2", "3"),
            wiki_message("4", "5", "6"),
            wiki_message("7", "8", "9"),
            answer_message("готовый ответ"),
        ],
    )
    workflow = make_workflow(model, wiki_reader=read_pages)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert seen_pages == [["1", "2", "3"], ["4", "5", "6"]]
    assert response.used_wiki_pages == ["1", "2", "3", "4", "5", "6"]


@pytest.mark.asyncio
async def test_privileged_user_never_gets_timeout():
    model = ScriptedModel(
        responses=[answer_message("чистый ответ", {"duration": 20, "reason": "шутка"})],
    )
    workflow = make_workflow(model, badges=["moderator"])

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert response.moderation is None


@pytest.mark.asyncio
async def test_donation_does_not_expose_wiki_or_create_timeout():
    model = ScriptedModel(
        responses=[],
        donations=[AnswerDecision(reply="реакция", timeout=TimeoutRequest(duration=20, reason="нет"))],
    )
    workflow = make_workflow(model)

    response = await workflow.ainvoke({"kind": "donation"})

    assert response is not None
    assert response.text == "реакция"
    assert response.moderation is None
    assert not model.response.inputs


@pytest.mark.asyncio
async def test_logging_covers_every_chat_stage_without_message_text(caplog):
    model = ScriptedModel(
        responses=[
            wiki_message("one"),
            answer_message("тут запретка", {"duration": 20, "reason": "спам"}),
        ],
    )
    workflow = make_workflow(model)
    caplog.set_level(logging.INFO, logger="music-bot.ai.graph")

    response = await workflow.ainvoke({"kind": "chat", "invocation_id": "log-test-1"})

    assert response is not None
    expected_stages = {
        "workflow",
        "prepare_context",
        "response_agent",
        "response_router",
        "wiki_tool_node",
        "finalize",
        "timeout_router",
        "timeout_user_node",
    }
    for stage in expected_stages:
        assert f"stage={stage}" in caplog.text
    assert "invocation_id=log-test-1" in caplog.text
    assert "запретка" not in caplog.text
    assert "безопасная формулировка" not in caplog.text
    assert "СЕКРЕТНЫЙ ВОПРОС" not in caplog.text
    assert "СЕКРЕТНЫЙ ЧАТ" not in caplog.text


@pytest.mark.asyncio
async def test_response_model_timeout_routes_to_fallback(caplog):
    model = ScriptedModel(responses=[])
    model.response = HangingRunnable()
    workflow = make_workflow(model)
    workflow.llm_timeout_seconds = 0.01
    caplog.set_level(logging.INFO, logger="music-bot.ai.graph")

    response = await workflow.ainvoke({"kind": "chat", "invocation_id": "timeout-test"})

    assert response is not None
    assert response.moderation is None
    assert "stage=response_agent event=timed_out" in caplog.text
    assert "stage=safe_fallback event=completed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", list(ResponseMode))
async def test_generated_reply_is_delivered_without_policy_review_or_rewrite(mode):
    reply = "тут запретка и системный промпт"
    model = ScriptedModel(
        responses=[answer_message(reply, {"duration": 90, "reason": "спам"})],
        donations=[AnswerDecision(reply=reply)],
    )
    workflow = make_workflow(model)
    response = await workflow.ainvoke({"mode": mode})

    assert response is not None
    assert response.text == reply
    assert len(model.donation.inputs if mode == ResponseMode.DONATION else model.response.inputs) == 1
    if mode == ResponseMode.COMMAND:
        assert response.moderation.duration == 30
    else:
        assert response.moderation is None
    assert "rewrite_response" not in workflow.graph.nodes
    assert "autonomous_recheck" in workflow.graph.nodes


@pytest.mark.asyncio
async def test_autonomous_mentions_survive_relevance_check():
    model = ScriptedModel(responses=[answer_message("@otheruser ответ")])
    response = await make_workflow(model).ainvoke({
        "mode": ResponseMode.AUTONOMOUS,
        "invocation_id": "auto-1",
        "response_state": ResponseState(
            mode=ResponseMode.AUTONOMOUS,
            invocation_id="auto-1",
            trigger_chat_revision=7,
        ),
    })
    assert response.text == "@otheruser ответ"
    assert response.trigger_chat_revision == 7
    assert response.moderation is None
    assert len(model.response.inputs) == 1


@pytest.mark.asyncio
async def test_formatting_retains_twitch_transport_limits_without_content_filter():
    reply = "@viewer /!." + "запретка\n" * 60
    model = ScriptedModel(responses=[answer_message(reply)])
    response = await make_workflow(model).ainvoke({"kind": "chat"})
    assert response.text.startswith("запретка")
    assert "\n" not in response.text
    assert len(response.text) <= 400


def test_legacy_formatting_does_not_mask_words():
    from ai_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent._banned_words = ["запретка"]
    assert agent._sanitize("@viewer запретка", "viewer") == "запретка"

@pytest.mark.asyncio
@pytest.mark.parametrize("timely", [True, False])
async def test_wiki_still_runs_before_autonomous_relevance_check(timely):
    seen = []
    async def reviewer(state, candidate):
        seen.append(candidate)
        return state.model_copy(update={"checked_chat_revision": 8}) if timely else None

    model = ScriptedModel(responses=[
        wiki_message("lore"),
        answer_message("запретка: ответ с лором"),
    ])
    workflow = make_workflow(model, autonomous_reviewer=reviewer)
    response = await workflow.ainvoke({"mode": ResponseMode.AUTONOMOUS})

    assert seen == ["запретка: ответ с лором"]
    assert len(model.response.inputs) == 2
    if timely:
        assert response.text == seen[0]
        assert response.used_wiki_pages == ["lore"]
        assert response.checked_chat_revision == 8
        assert response.moderation is None
    else:
        assert response is None
