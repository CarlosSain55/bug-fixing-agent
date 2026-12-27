"""Test the agent's own code with a scripted fake model: free, fast and repeatable."""
import json
from types import SimpleNamespace as NS

import pytest
from openai.types.chat import ChatCompletionMessage

import agent

FIXED_CART = agent.CART.replace("price + quantity", "price * quantity").replace(
    "amount - percent", "amount * (1 - percent / 100)"
)


class FakeClient:
    """Plays back a list of (tool name, arguments) steps, then says it is done."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.requests = []
        self.chat = NS(completions=self)  # so client.chat.completions.create(...) works

    def create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        reply = {"role": "assistant", "content": "done"}
        if self.steps:
            name, args = self.steps.pop(0)
            call = {
                "id": f"call_{len(self.requests)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            reply = {"role": "assistant", "content": None, "tool_calls": [call]}
        message = ChatCompletionMessage.model_validate(reply)
        return NS(choices=[NS(message=message)], usage=NS(total_tokens=2))


@pytest.fixture(autouse=True)
def repo(tmp_path, monkeypatch):
    """Give every test its own fresh practice repo."""
    monkeypatch.setattr(agent, "REPO", tmp_path.resolve() / "repo")
    agent.setup()


def test_agent_fixes_the_repo():
    steps = [("run_tests", {}), ("write_file", {"path": "cart.py", "content": FIXED_CART})]
    assert agent.run_agent(FakeClient(steps), "fix it") is True


def test_claiming_success_without_a_fix_fails():
    assert agent.run_agent(FakeClient([]), "fix it") is False


def test_stops_at_the_step_limit():
    client = FakeClient([("list_files", {})] * 100)
    assert agent.run_agent(client, "fix it") is False
    assert len(client.requests) == agent.MAX_STEPS


def test_tool_errors_go_back_to_the_model():
    client = FakeClient([("read_file", {"path": "missing.py"})])
    agent.run_agent(client, "fix it")
    result = client.requests[1]["messages"][-1]
    assert result["role"] == "tool"
    assert result["tool_call_id"] == "call_1"
    assert result["content"].startswith("ERROR")


def test_broken_json_from_the_model_is_handled():
    assert agent.call_tool("read_file", '{"path": ').startswith("ERROR")


@pytest.mark.parametrize("path", ["../secret.txt", "/etc/passwd"])
def test_cannot_leave_the_repo(path):
    assert "outside the repo" in agent.call_tool("read_file", json.dumps({"path": path}))


def test_cannot_edit_tests():
    args = json.dumps({"path": "test_cart.py", "content": ""})
    assert "read-only" in agent.call_tool("write_file", args)
    assert (agent.REPO / "test_cart.py").read_text(encoding="utf-8") == agent.TESTS


def test_model_written_code_cannot_see_the_api_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "secret")
    check = "import os\n\n\ndef test_key():\n    assert 'LLM_API_KEY' not in os.environ\n"
    (agent.REPO / "test_cart.py").write_text(check, encoding="utf-8")
    assert agent.run_tests().startswith("exit code 0\n")


@pytest.mark.parametrize("effort", [None, "none"])
def test_reasoning_effort_is_only_sent_when_set(monkeypatch, effort):
    monkeypatch.setattr(agent, "REASONING_EFFORT", effort)
    client = FakeClient([])
    agent.run_agent(client, "fix it")
    assert client.requests[0].get("reasoning_effort") == effort
    assert ("reasoning_effort" in client.requests[0]) == (effort is not None)
