#!/usr/bin/env python3
"""
Discord LLM Model Tester for Syncoe Rei.

Sends a test prompt through the Hermes API server and verifies the model responds.

Usage:
    python discord_model_test.py                          # Test default model (zai/glm-5.1)
    python discord_model_test.py -m zai/glm-5.1           # Test specific model
    python discord_model_test.py -m minimaxai/minimax-m2.7
    python discord_model_test.py --list                   # List available models
    python discord_model_test.py --local                  # Test via CLI (no API server)
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_MODEL = "zai/glm-5.1"
API_BASE = "http://localhost:8642"

API_KEY = os.environ.get("HERMES_API_KEY", "")
if not API_KEY:
    env_path = Path.home() / ".hermes" / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("API_SERVER_KEY="):
                API_KEY = line.split("=", 1)[1].strip().strip('"').strip("'")
                break

TEST_PROMPTS = {
    "basic": "Reply with exactly: MODEL_TEST_OK. Nothing else.",
    "reasoning": "What is 17 * 23? Reply with just the number.",
    "identity": "What model are you? Reply with your model name only.",
    "code": "Write a Python one-liner that reverses a string. Reply with only the code.",
    "creative": "In exactly 5 words, describe artificial intelligence.",
}

ICONS = {"pass": "+", "fail": "x", "info": ">"}


def icon(kind):
    return ICONS.get(kind, "*")


# ── API helper ─────────────────────────────────────────────────────────────────

def api_request(endpoint, data=None, method="GET", api_base=API_BASE):
    url = f"{api_base}{endpoint}"
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    body = json.dumps(data).encode("utf-8") if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8")), resp.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw), e.code
        except json.JSONDecodeError:
            return {"error": raw}, e.code
    except urllib.error.URLError as e:
        return {"error": f"Connection failed: {e.reason}"}, 503


# ── Commands ───────────────────────────────────────────────────────────────────

def list_models(api_base):
    result, status = api_request("/v1/models", api_base=api_base)
    if status != 200:
        print(f"  [{icon('fail')}] Failed: {result}")
        return
    models = result.get("data", [])
    print(f"  Available models ({len(models)}):\n")
    for m in models:
        mid = m.get("id", "?")
        root = m.get("root", "")
        suffix = f"  (via {root})" if root and root != mid else ""
        print(f"    - {mid}{suffix}")
    print()


def test_via_api(model, prompt_key, api_base):
    prompt = TEST_PROMPTS.get(prompt_key, TEST_PROMPTS["basic"])
    print(f"  [{icon('info')}] Model:   {model}")
    print(f"  [{icon('info')}] Prompt:  {prompt_key} -> \"{prompt}\"\n")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful test assistant. Follow instructions exactly."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 256,
        "temperature": 0.1,
    }

    start = time.time()
    result, status = api_request("/v1/chat/completions", data=payload, method="POST", api_base=api_base)
    elapsed = time.time() - start

    if status != 200:
        print(f"  [{icon('fail')}] HTTP {status}: {json.dumps(result, indent=2)[:500]}")
        return False

    choices = result.get("choices", [])
    if not choices:
        print(f"  [{icon('fail')}] No choices in response")
        return False

    content = choices[0].get("message", {}).get("content", "").strip()
    usage = result.get("usage", {})

    print(f"  [{icon('pass')}] Response in {elapsed:.1f}s")
    print(f"           Content:  {content[:300]}")
    if usage:
        print(f"           Tokens:   prompt={usage.get('prompt_tokens', '?')}, "
              f"completion={usage.get('completion_tokens', '?')}, "
              f"total={usage.get('total_tokens', '?')}")

    if prompt_key == "basic":
        ok = "MODEL_TEST_OK" in content.upper()
        if ok:
            print(f"\n  [{icon('pass')}] Model responded with expected marker")
        else:
            print(f"\n  [!] Model responded but missing MODEL_TEST_OK (still functional)")
        return True

    print(f"\n  [{icon('pass')}] Model responded successfully")
    return True


def test_via_cli(model, prompt_key):
    prompt = TEST_PROMPTS.get(prompt_key, TEST_PROMPTS["basic"])
    print(f"  [{icon('info')}] Model:   {model}")
    print(f"  [{icon('info')}] Prompt:  {prompt_key} -> \"{prompt}\"\n")

    cmd = ["hermes", "chat", "-q", prompt, "-m", model, "-Q"]
    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        elapsed = time.time() - start
    except subprocess.TimeoutExpired:
        print(f"  [{icon('fail')}] Timed out after 120s")
        return False
    except FileNotFoundError:
        print(f"  [{icon('fail')}] 'hermes' not in PATH")
        return False

    output = proc.stdout.strip()
    if proc.returncode != 0:
        print(f"  [{icon('fail')}] Exit code {proc.returncode}")
        print(f"           stderr: {proc.stderr[:500]}")
        return False

    print(f"  [{icon('pass')}] Response in {elapsed:.1f}s")
    for line in output.splitlines()[-8:]:
        print(f"           {line}")
    return True


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Test LLM models via the Syncoe Rei Hermes gateway.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    Test default model (zai/glm-5.1)
  %(prog)s -m zai/glm-5.1                     Test specific model
  %(prog)s -m minimaxai/minimax-m2.7          Test another model
  %(prog)s --list                              List available models
  %(prog)s --local                             Test via CLI (no API server)
  %(prog)s -p identity                         Test with identity prompt
        """,
    )
    p.add_argument("-m", "--model", default=DEFAULT_MODEL, help=f"Model (default: {DEFAULT_MODEL})")
    p.add_argument("-p", "--prompt", default="basic", choices=list(TEST_PROMPTS.keys()), help="Prompt type")
    p.add_argument("--list", action="store_true", help="List models and exit")
    p.add_argument("--local", action="store_true", help="Test via CLI")
    p.add_argument("--api-url", default=API_BASE, help=f"API URL (default: {API_BASE})")
    args = p.parse_args()

    api_base = args.api_url

    print()
    print("  ============================================")
    print("    Syncoe Rei - LLM Model Tester")
    print("  ============================================")
    print()

    if args.list:
        list_models(api_base)
        return

    if args.local:
        ok = test_via_cli(args.model, args.prompt)
    else:
        ok = test_via_api(args.model, args.prompt, api_base)

    print()
    print("  ============================================")
    if ok:
        print(f"  RESULT: [{icon('pass')}] {args.model} - PASS")
    else:
        print(f"  RESULT: [{icon('fail')}] {args.model} - FAIL")
    print("  ============================================")
    print()

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
