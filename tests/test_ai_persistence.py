from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

import ai_agent as ai_agent_module
from ai_agent import AIAgent
from ai_workflows import WikiUpdateResult
from config import config


@pytest.fixture(autouse=True)
def isolate_memory_backup(monkeypatch):
    memory_path = Path(f"test-ai-memory-{uuid4().hex}.json").resolve()
    monkeypatch.setattr(ai_agent_module, "_MEMORY_FILE", memory_path)
    yield
    memory_path.unlink(missing_ok=True)


def test_openrouter_timeout_is_converted_from_seconds_to_sdk_milliseconds(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(config, "AI_LLM_TIMEOUT_SECONDS", 30.0)

    agent = AIAgent()

    assert agent._langchain_model is not None
    assert agent._langchain_model.request_timeout == 30_000
    assert agent._langchain_model.client.sdk_configuration.timeout_ms == 30_000


class FakeWiki:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True)
        self.pages = {"lore": "old page"}
        self.logs = []

    def page_names(self):
        return sorted(self.pages)

    def read_page(self, name):
        return self.pages.get(name, "")

    def index_text(self):
        return "lore — existing page"

    def append_log(self, message):
        self.logs.append(message)


class FakeWikiAgent:
    def __init__(self, wiki: FakeWiki, *, change: bool, cancel: bool = False) -> None:
        self.wiki = wiki
        self.change = change
        self.cancel = cancel
        self.invocations = []
        self.configs = []

    async def ainvoke(self, invocation, config):
        self.invocations.append(invocation)
        self.configs.append(config)
        messages = []
        changed_pages = []
        if self.change:
            self.wiki.pages["lore"] = "updated page"
            changed_pages = ["lore"]
            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/wiki/lore.md", "content": "updated page"},
                            "id": "write-1",
                            "type": "tool_call",
                        }
                    ],
                )
            )
        if self.cancel:
            raise asyncio.CancelledError
        return {
            "messages": messages,
            "structured_response": WikiUpdateResult(changed_pages=changed_pages),
        }


def test_deep_wiki_agent_does_not_expose_competing_structured_output(monkeypatch):
    captured = {}

    class FakeModel:
        def model_copy(self, **kwargs):
            return self

    agent = object.__new__(AIAgent)
    agent._langchain_model = FakeModel()
    agent._checkpoint_saver = None
    agent.wiki = FakeWiki(Path(f"test-wiki-{uuid4().hex}").resolve())
    monkeypatch.setattr(AIAgent, "_deepagents_profile_registered", True)
    monkeypatch.setattr(
        ai_agent_module,
        "create_deep_agent",
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    agent._create_deep_wiki_agent()

    assert "response_format" not in captured
    shutil.rmtree(agent.wiki.root, ignore_errors=True)


@pytest.mark.asyncio
async def test_wiki_noop_preserves_full_log_for_retry(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    wiki_path = Path(f"test-wiki-{uuid4().hex}").resolve()
    agent = AIAgent()
    agent.wiki = FakeWiki(wiki_path)
    agent.memory.session_log = [
        f"@viewer: message {index} " + ("x" * 500) for index in range(15)
    ]
    fake = FakeWikiAgent(agent.wiki, change=False)
    agent._deep_wiki_agent = fake
    old_thread = agent._wiki_thread_id

    changed = await agent._update_wiki_deepagents("test")

    assert changed is False
    assert len(agent.memory.session_log) == 15
    assert (agent.wiki.root / "_pending-session.log").exists()
    assert agent._wiki_thread_id != old_thread
    task = fake.invocations[0]["messages"][0]["content"]
    assert "@viewer: message 0" in task
    assert "@viewer: message 14" in task
    assert len(task) > 7_000
    assert "<session_log>" in task
    assert len(fake.invocations) == 2
    assert fake.configs[0] == fake.configs[1]
    shutil.rmtree(wiki_path, ignore_errors=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_finish", ["length", "stop"])
async def test_wiki_continues_read_only_result_and_commits_real_write(monkeypatch, tmp_path, first_finish):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    agent = AIAgent()
    agent.wiki = FakeWiki(tmp_path / "wiki")
    agent.memory.session_log = [f"@viewer: event {i}" for i in range(15)]

    class ReadThenWrite(FakeWikiAgent):
        async def ainvoke(self, invocation, config):
            if not self.invocations:
                self.invocations.append(invocation)
                self.configs.append(config)
                return {"messages": [AIMessage(content="", response_metadata={"finish_reason": first_finish})]}
            return await super().ainvoke(invocation, config)

    fake = ReadThenWrite(agent.wiki, change=True)
    agent._deep_wiki_agent = fake
    assert await agent._update_wiki_deepagents("test") is True
    assert len(fake.invocations) == 2
    assert fake.configs[0] == fake.configs[1]
    assert "files" not in fake.invocations[1]  # continue the checkpoint, don't resubmit the batch
    assert not (agent.wiki.root / "_pending-session.log").exists()
    assert agent.memory.session_log == []
    assert agent.wiki.pages["lore"] == "updated page"


@pytest.mark.asyncio
async def test_wiki_repeated_token_limit_preserves_batch_even_after_partial_write(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    agent = AIAgent()
    agent.wiki = FakeWiki(tmp_path / "wiki")
    original = [f"@viewer: event {i}" for i in range(15)]
    agent.memory.session_log = original.copy()

    class Truncated(FakeWikiAgent):
        async def ainvoke(self, invocation, config):
            result = await super().ainvoke(invocation, config)
            result["messages"].append(AIMessage(content="", response_metadata={"finish_reason": "length"}))
            return result

    fake = Truncated(agent.wiki, change=True)
    agent._deep_wiki_agent = fake
    assert await agent._update_wiki_deepagents("test") is False
    assert len(fake.invocations) == 2
    assert agent.memory.session_log == original
    assert (agent.wiki.root / "_pending-session.log").read_text(encoding="utf-8").splitlines() == original
    assert "finish_reason=length" in caplog.text
    assert any("частичных правок" in entry for entry in agent.wiki.logs)


@pytest.mark.asyncio
async def test_wiki_log_is_cleared_only_after_real_file_change(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    wiki_path = Path(f"test-wiki-{uuid4().hex}").resolve()
    agent = AIAgent()
    agent.wiki = FakeWiki(wiki_path)
    agent.memory.session_log = [f"@viewer: message {index}" for index in range(15)]
    pending = agent.wiki.root / "_pending-session.log"
    pending.write_text("@old: pending event\n", encoding="utf-8")
    agent._deep_wiki_agent = FakeWikiAgent(agent.wiki, change=True)

    changed = await agent._update_wiki_deepagents("test")

    assert changed is True
    assert agent.memory.session_log == []
    assert not pending.exists()
    assert agent.wiki.logs
    assert agent._deep_wiki_agent.configs[0]["recursion_limit"] == ai_agent_module._WIKI_MAX_ROUNDS
    shutil.rmtree(wiki_path, ignore_errors=True)


@pytest.mark.asyncio
async def test_wiki_processes_bounded_prefix_and_keeps_unprocessed_tail(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    wiki_path = Path(f"test-wiki-{uuid4().hex}").resolve()
    agent = AIAgent()
    agent.wiki = FakeWiki(wiki_path)
    agent.memory.session_log = [
        f"@viewer: message {index} " + ("x" * 1900) for index in range(80)
    ]
    fake = FakeWikiAgent(agent.wiki, change=True)
    agent._deep_wiki_agent = fake

    changed = await agent._update_wiki_deepagents("test")

    assert changed is True
    task = fake.invocations[0]["messages"][0]["content"]
    assert "@viewer: message 0" in task
    assert "@viewer: message 79" not in task
    assert len(task) < 100_000
    pending = (wiki_path / "_pending-session.log").read_text(encoding="utf-8")
    assert "@viewer: message 79" in pending
    assert agent.memory.session_log == []
    shutil.rmtree(wiki_path, ignore_errors=True)


@pytest.mark.asyncio
async def test_wiki_timeout_records_partial_changes_and_keeps_pending_log(monkeypatch):
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    wiki_path = Path(f"test-wiki-{uuid4().hex}").resolve()
    agent = AIAgent()
    agent.wiki = FakeWiki(wiki_path)
    agent.memory.session_log = [f"@viewer: message {index}" for index in range(15)]
    fake = FakeWikiAgent(agent.wiki, change=True, cancel=True)
    agent._deep_wiki_agent = fake

    with pytest.raises(asyncio.CancelledError):
        await agent._update_wiki_deepagents("timeout test")

    assert len(agent.memory.session_log) == 15
    assert (wiki_path / "_pending-session.log").exists()
    assert any("частичных правок" in entry for entry in agent.wiki.logs)
    assert fake.invocations[0]["files"]["/session-log.md"]
    shutil.rmtree(wiki_path, ignore_errors=True)


@pytest.mark.asyncio
async def test_json_summaries_are_migrated_to_sqlite_idempotently(monkeypatch):
    db_path = Path(f"test-ai-state-{uuid4().hex}.sqlite3").resolve()
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(config, "AI_STATE_DB", str(db_path))
    monkeypatch.setattr(config, "AI_WIKI_ENGINE", "legacy")

    agent = AIAgent()
    agent.memory.user_summaries = {"viewer": "первое досье"}
    await agent._initialize_persistence()

    item = await agent._summary_store.aget(agent._summary_namespace(), "viewer")
    assert item is not None
    assert item.value["summary"] == "первое досье"
    marker = await agent._summary_store.aget(("migrations", "ai_memory"), "json-v1")
    assert marker is not None
    assert marker.value["imported"] == 1
    await agent.stop()

    second = AIAgent()
    second.memory.user_summaries = {}
    await second._initialize_persistence()
    assert second.memory.user_summaries["viewer"] == "первое досье"
    await second.stop()
    db_path.unlink(missing_ok=True)


@pytest.mark.asyncio
async def test_summary_consumes_only_users_returned_by_model(monkeypatch):
    db_path = Path(f"test-ai-state-{uuid4().hex}.sqlite3").resolve()
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(config, "AI_STATE_DB", str(db_path))
    monkeypatch.setattr(config, "AI_WIKI_ENGINE", "legacy")

    agent = AIAgent()
    agent.record_message("one", "сообщение один")
    agent.record_message("two", "сообщение два")
    await agent._initialize_persistence()

    class Structured:
        async def ainvoke(self, messages):
            from ai_workflows import UserSummary, UserSummaryBatch

            return UserSummaryBatch(users=[UserSummary(username="one", summary="готово")])

    class SummaryModel:
        def with_structured_output(self, schema, **kwargs):
            return Structured()

    agent._summary_langchain_model = SummaryModel()
    await agent._summarize_users()

    assert "one" not in agent.memory._pending
    assert agent.memory._pending["two"] == ["сообщение два"]
    await agent.stop()
    db_path.unlink(missing_ok=True)
