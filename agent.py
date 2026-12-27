"""Stage 1: a bug-fixing agent in one file, with no framework and no paid API.

Setup:
    Install Ollama from https://ollama.com, then: ollama pull qwen3:8b
    pip install -r requirements.txt
Run:
    python agent.py --setup    create practice_repo/ with bugs in it (also resets it)
    python agent.py            let the agent fix it
"""
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path("practice_repo").resolve()
# Works with any OpenAI-compatible service. The default is Ollama on your own computer.
BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LLM_MODEL", "qwen3:8b")
# Optional. "none" turns off a thinking model's long reasoning, which is slow without a GPU
REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT")
MAX_STEPS = 15  # Without a cap, a confused agent loops forever

SYSTEM = """You fix bugs in a small Python repo.
Run the tests first, read the relevant code, make the smallest fix, then run the tests again.
Never edit test files. Stop when all tests pass and summarise what was wrong."""


# ---------- 1. Tools: ordinary Python functions ----------
def safe_path(path):
    """Refuse any path outside the practice repo."""
    full = (REPO / path).resolve()
    if not full.is_relative_to(REPO):
        raise ValueError("path is outside the repo")
    return full


def list_files():
    files = [p for p in REPO.rglob("*.py") if p.is_file()]
    return "\n".join(sorted(p.relative_to(REPO).as_posix() for p in files))


def read_file(path):
    return safe_path(path).read_text(encoding="utf-8")


def write_file(path, content):
    full = safe_path(path)
    if full.name.startswith("test_") or full.name == "conftest.py":
        raise ValueError("test files are read-only: fix the code instead")
    full.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} characters to {path}"


def run_tests():
    # This runs code the model wrote, so don't let that code see your API key
    env = {k: v for k, v in os.environ.items() if k != "LLM_API_KEY"}
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=60, check=False,
        )
    except subprocess.TimeoutExpired:
        return "tests timed out after 60 seconds: is there an infinite loop?"
    return f"exit code {result.returncode}\n{(result.stdout + result.stderr)[-4000:]}"


TOOLS = {f.__name__: f for f in (list_files, read_file, write_file, run_tests)}


# ---------- 2. Descriptions: all the model ever sees of your tools ----------
def schema(name, description, **params):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOL_SCHEMAS = [
    schema("list_files", "List every Python file in the repo."),
    schema("read_file", "Read one file.", path="Path relative to the repo root"),
    schema("write_file", "Replace a file's whole content. Read the file first.",
           path="Path relative to the repo root", content="The complete new file content"),
    schema("run_tests", "Run the test suite and return its output."),
]


def call_tool(name, arguments):
    """Run one tool. Errors are returned as text so the model can recover."""
    try:
        return TOOLS[name](**json.loads(arguments or "{}"))
    except Exception as e:  # noqa: BLE001 (any tool error should reach the model)
        return f"ERROR {type(e).__name__}: {e}"


# ---------- 3. The loop: this is the agent ----------
def run_agent(client, goal):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": goal}]
    tokens = 0
    options = {"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else {}

    for step in range(1, MAX_STEPS + 1):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SCHEMAS, **options
        )
        if response.usage:
            tokens += response.usage.total_tokens
        message = response.choices[0].message
        # The model has no memory, so the whole history is sent every time
        messages.append(message.model_dump(exclude_none=True))

        if message.content:
            print(f"\n[{step}] {message.content}")

        if not message.tool_calls:
            print("\nStopped: the model asked for no more tools")
            break

        for call in message.tool_calls:
            output = call_tool(call.function.name, call.function.arguments)
            status = output.splitlines()[0][:80] if output else "(empty)"
            print(f"[{step}] {call.function.name} -> {status}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
    else:
        print(f"\nStopped: reached the {MAX_STEPS}-step limit")

    # Don't trust the model's claim that it is done: check
    passed = run_tests().startswith("exit code 0\n")
    print(f"Tests pass: {passed} | steps: {step} | tokens: {tokens}")
    return passed


# ---------- Practice repo ----------
CART = '''def subtotal(items):
    """items is a list of (price, quantity) pairs."""
    return sum(price + quantity for price, quantity in items)


def discount(amount, percent):
    """Return amount after taking percent off."""
    return amount - percent


def total(items, percent=0):
    return round(discount(subtotal(items), percent), 2)
'''

TESTS = '''from cart import discount, subtotal, total


def test_subtotal():
    assert subtotal([(10, 2), (5, 1)]) == 25


def test_discount():
    assert discount(200, 10) == 180


def test_total():
    assert total([(12.5, 4)], 20) == 40


def test_empty_cart():
    assert total([]) == 0
'''


def setup():
    REPO.mkdir(exist_ok=True)
    (REPO / "cart.py").write_text(CART, encoding="utf-8")
    (REPO / "test_cart.py").write_text(TESTS, encoding="utf-8")
    print(f"Created {REPO}")


if __name__ == "__main__":
    if "--setup" in sys.argv:
        setup()
    elif not REPO.exists():
        sys.exit("Run this first: python agent.py --setup")
    else:
        from openai import OpenAI

        # Ollama ignores the key, but the client library insists on having one
        key = os.environ.get("LLM_API_KEY", "ollama")
        llm = OpenAI(base_url=BASE_URL, api_key=key, max_retries=5)
        ok = run_agent(llm, "The tests are failing. Find and fix the bugs.")
        sys.exit(0 if ok else 1)  # CI reads this: a non-zero exit code fails the job
