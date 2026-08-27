from __future__ import annotations

import asyncio
import logging
from collections import deque

import pytest
from langchain_core.messages import AIMessage

from ai_workflows import (
    AIResponseWorkflow,
    AnswerDecision,
    AnswerRewrite,
    ContextBundle,
    PolicyRules,
    PolicyVerdict,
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
    def __init__(self, *, responses, policies, rewrites=(), donations=()):
        self.response = ScriptedRunnable(responses)
        self.policy = ScriptedRunnable(policies)
        self.rewrite = ScriptedRunnable(rewrites)
        self.donation = ScriptedRunnable(donations)

    def bind_tools(self, tools):
        self.bound_tools = tools
        return self.response

    def with_structured_output(self, schema, **kwargs):
        if schema is AnswerDecision:
            return self.donation
        if schema is PolicyVerdict:
            return self.policy
        if schema is AnswerRewrite:
            return self.rewrite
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


def make_workflow(model, *, wiki_reader=lambda pages: "wiki content", badges=None):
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
        system_prompt_factory=lambda: "SYSTEM PERSONA",
        context_factory=context_factory,
        wiki_reader=wiki_reader,
        policy=policy,
        max_tool_rounds=4,
        max_wiki_rounds=2,
        max_wiki_pages=6,
    )


@pytest.mark.asyncio
async def test_finalize_receives_only_reply_and_rules_and_timeout_is_clamped():
    model = ScriptedModel(
        responses=[answer_message("чистый ответ", {"duration": 90, "reason": "хамство"})],
        policies=[PolicyVerdict(allowed=True)],
    )
    workflow = make_workflow(model)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert response.text == "чистый ответ"
    assert response.moderation is not None
    assert response.moderation.duration == 30
    policy_input = "\n".join(str(message.content) for message in model.policy.inputs[0])
    assert "чистый ответ" in policy_input
    assert "СЕКРЕТНЫЙ ВОПРОС" not in policy_input
    assert "СЕКРЕТНЫЙ ЧАТ" not in policy_input
    assert "СЕКРЕТНОЕ ДОСЬЕ" not in policy_input
    assert "СЕКРЕТНЫЙ ИНДЕКС" not in policy_input
    assert "TimeoutRequest" not in policy_input
    assert "единственная задача" in policy_input
    assert "НЕ отклоняй обычный мат" in policy_input


@pytest.mark.asyncio
async def test_model_can_read_only_the_requested_number_of_wiki_pages():
    seen_pages = []

    def read_pages(pages):
        seen_pages.append(pages)
        return "прочитанный лор"

    model = ScriptedModel(
        responses=[wiki_message("one", "two", "three", "four"), answer_message("ответ с лором")],
        policies=[PolicyVerdict(allowed=True)],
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
        policies=[PolicyVerdict(allowed=True)],
    )
    workflow = make_workflow(model, wiki_reader=read_pages)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert seen_pages == [["1", "2", "3"], ["4", "5", "6"]]
    assert response.used_wiki_pages == ["1", "2", "3", "4", "5", "6"]


@pytest.mark.asyncio
async def test_forbidden_reply_is_rewritten_then_checked_again():
    model = ScriptedModel(
        responses=[answer_message("тут запретка", {"duration": 20, "reason": "спам"})],
        policies=[PolicyVerdict(allowed=True), PolicyVerdict(allowed=True)],
        rewrites=[AnswerRewrite(reply="тут уже чисто")],
    )
    workflow = make_workflow(model)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert response.text == "тут уже чисто"
    assert response.moderation is not None
    assert response.moderation.duration == 20
    assert len(model.policy.inputs) == 2


@pytest.mark.asyncio
async def test_overcautious_reviewer_cannot_reject_ordinary_toxic_reply():
    model = ScriptedModel(
        responses=[answer_message("Ну ты и клоун, конечно")],
        policies=[
            PolicyVerdict(
                allowed=False,
                violations=["format_violation", "prompt_leak"],
                rewrite_guidance="Сделай ответ вежливым",
            )
        ],
    )
    workflow = make_workflow(model)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert response.text == "Ну ты и клоун, конечно"
    assert not model.rewrite.inputs


@pytest.mark.asyncio
async def test_second_policy_failure_uses_fallback_and_drops_timeout():
    model = ScriptedModel(
        responses=[answer_message("запретка", {"duration": 20, "reason": "спам"})],
        policies=[PolicyVerdict(allowed=True), PolicyVerdict(allowed=True)],
        rewrites=[AnswerRewrite(reply="всё ещё запретка")],
    )
    workflow = make_workflow(model)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert "запретка" not in response.text
    assert response.moderation is None


@pytest.mark.asyncio
async def test_policy_provider_error_uses_fallback_without_timeout():
    model = ScriptedModel(
        responses=[answer_message("обычный текст", {"duration": 20, "reason": "спам"})],
        policies=[RuntimeError("provider down")],
    )
    workflow = make_workflow(model)

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert response.text != "обычный текст"
    assert response.moderation is None


@pytest.mark.asyncio
async def test_privileged_user_never_gets_timeout():
    model = ScriptedModel(
        responses=[answer_message("чистый ответ", {"duration": 20, "reason": "шутка"})],
        policies=[PolicyVerdict(allowed=True)],
    )
    workflow = make_workflow(model, badges=["moderator"])

    response = await workflow.ainvoke({"kind": "chat"})

    assert response is not None
    assert response.moderation is None


def test_policy_detects_obfuscation_and_zero_width():
    policy = PolicyRules(["запретка"])

    assert policy.detect("з.а.п.р.е.т.к.а") == ["banned_expression"]
    assert policy.detect("зап\u200bретка") == ["banned_expression"]


@pytest.mark.asyncio
async def test_donation_does_not_expose_wiki_or_create_timeout():
    model = ScriptedModel(
        responses=[],
        donations=[AnswerDecision(reply="реакция", timeout=TimeoutRequest(duration=20, reason="нет"))],
        policies=[PolicyVerdict(allowed=True)],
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
        policies=[PolicyVerdict(allowed=True), PolicyVerdict(allowed=True)],
        rewrites=[AnswerRewrite(reply="безопасная формулировка")],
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
        "finalize_router",
        "rewrite_response",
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
    model = ScriptedModel(responses=[], policies=[])
    model.response = HangingRunnable()
    workflow = make_workflow(model)
    workflow.llm_timeout_seconds = 0.01
    caplog.set_level(logging.INFO, logger="music-bot.ai.graph")

    response = await workflow.ainvoke({"kind": "chat", "invocation_id": "timeout-test"})

    assert response is not None
    assert response.moderation is None
    assert not model.policy.inputs
    assert "stage=response_agent event=timed_out" in caplog.text
    assert "stage=safe_fallback event=completed" in caplog.text
