"""Live demo (Step 10): type a request, see the trained model's tool call.

Runs on a laptop (Apple Silicon via MPS, an NVIDIA GPU, or the CPU) with no
internet once the model is downloaded:

    python -m skylark_lora.demo --adapter runs/lora-r16-v2/best.safetensors

then open http://localhost:8000. Each request is answered twice by the same
loaded model: with the LoRA adapter switched on (the trained model) and off
(plain Qwen3-1.7B). Switching it off sets every LoRA layer's scaling to 0,
which gives exactly the base model's output, so only one copy of the 1.7B
weights is in memory.

The prompt is built by the same code as the exam (prompting.system_prompt and
build_prompt), so the demo shows what the evaluated model really does.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from skylark_lora.prompting import build_prompt, system_prompt
from skylark_lora.scoring import parse_output
from skylark_lora.tools import validate_call

PAGE = Path(__file__).resolve().parent / "demo_page.html"
DEFAULT_TODAY = "2026-12-09"
EXAMPLES = [
    "Two of us flying Boston to Denver on March 4",
    "Cheapest flights from Atlanta to Orlando on Dec 22",
    "Thinking about Chicago to Seattle. What do you have?",
    "Round trip Dulles to Miami, leaving Friday and coming back Sunday",
    "What's the weather like in Denver next week?",
    "Do I have any trips booked?",
    "My partner and I need to get from Philadelphia to Lisbon on April 2",
]

Backend = Callable[[str, str, bool], dict[str, Any]]


# ---------- Turning a model's text into something to show ----------


def chat_messages(today: str, text: str) -> list[dict[str, str]]:
    """The exam's zero-shot prompt for a single user message."""
    return [
        {"role": "system", "content": system_prompt(today)},
        {"role": "user", "content": text},
    ]


def _date(value: str) -> str:
    try:
        return dt.date.fromisoformat(value).strftime("%a %b %-d, %Y")
    except (TypeError, ValueError):
        return str(value)


def describe(name: str, args: dict[str, Any]) -> str:
    """One plain sentence for a valid call, for people reading the demo."""
    if name == "search_flights":
        parts = [
            f"Search flights {args['origin']} → {args['destination']} on {_date(args['departure_date'])}"
        ]
        if args.get("return_date"):
            parts.append(f"returning {_date(args['return_date'])}")
        adults = args.get("adults", 1)
        parts.append(f"{adults} adult{'s' if adults != 1 else ''}")
        if args.get("cabin", "economy") != "economy":
            parts.append(args["cabin"])
        if args.get("max_stops") is not None:
            parts.append(
                {0: "nonstop", 1: "max 1 stop", 2: "max 2 stops"}[args["max_stops"]]
            )
        return " · ".join(parts)
    if name in ("clarify", "decline", "respond"):
        verb = {"clarify": "Asks", "decline": "Declines", "respond": "Replies"}[name]
        text = args.get("question") or args.get("reason") or args.get("message") or ""
        return f"{verb}: {text}"
    if name == "list_bookings":
        return "Looks up your bookings"
    details = ", ".join(f"{k}={v}" for k, v in args.items())
    return f"{name.replace('_', ' ').capitalize()} ({details})"


def analyse(text: str) -> dict[str, Any]:
    """Parse and check one raw model output, the same way the scorer does."""
    call, format_ok = parse_output(text)
    result: dict[str, Any] = {"raw": text, "call": call, "format_ok": format_ok}
    if call is None:
        return {
            **result,
            "valid": False,
            "error": "no JSON call found",
            "summary": None,
        }
    verdict = validate_call(call)
    if not verdict.ok:
        return {**result, "valid": False, "error": verdict.error, "summary": None}
    args = verdict.arguments.model_dump(mode="json", exclude_none=True)
    return {
        **result,
        "valid": True,
        "error": None,
        "summary": describe(verdict.name, args),
    }


# ---------- The model ----------


def pick_device(requested: str = "auto", dtype_name: str = "auto") -> tuple[str, Any]:
    """Device and number format: GPU or Apple MPS in bfloat16 (as in training), CPU in float32."""
    import torch

    if requested != "auto":
        device = requested
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    if dtype_name != "auto":
        return device, getattr(torch, dtype_name)
    return device, torch.float32 if device == "cpu" else torch.bfloat16


def load_backend(
    model_id: str,
    adapter: Path,
    device: str = "auto",
    max_new_tokens: int = 160,
    dtype: str = "auto",
) -> Backend:
    """Load Qwen + the adapter once; return a function answering with it on and off."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from skylark_lora.lora import add_lora, load_lora, lora_layers, read_lora_config

    device, torch_dtype = pick_device(device, dtype)
    print(
        f"loading {model_id} on {device} ({str(torch_dtype).replace('torch.', '')}) ...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype).to(device)
    config = read_lora_config(adapter)
    add_lora(model, config["targets"], r=config["r"], alpha=config["alpha"])
    load_lora(model, adapter)
    model.eval()
    layers = lora_layers(model)
    scaling = layers[0].scaling

    def run(messages: list[dict[str, str]], adapter_on: bool) -> dict[str, Any]:
        for layer in layers:
            layer.scaling = scaling if adapter_on else 0.0
        prompt = build_prompt(tokenizer, messages)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        start = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        seconds = time.perf_counter() - start
        new_tokens = output[0, inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return {**analyse(text), "seconds": round(seconds, 1)}

    def backend(text: str, today: str, compare: bool) -> dict[str, Any]:
        messages = chat_messages(today, text)
        answer = {"lora": run(messages, adapter_on=True)}
        if compare:
            answer["base"] = run(messages, adapter_on=False)
        for layer in layers:
            layer.scaling = scaling
        return answer

    print("warming up ...", flush=True)
    backend("Do I have any trips booked?", DEFAULT_TODAY, compare=False)
    return backend


# ---------- The web page and its one endpoint ----------


def make_handler(backend: Backend, page: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: Any) -> None:
            self._send(status, json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                self._send(200, page.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/examples":
                self._json(200, {"examples": EXAMPLES, "today": DEFAULT_TODAY})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/api/answer":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                text = str(body["text"]).strip()
                today = dt.date.fromisoformat(
                    body.get("today", DEFAULT_TODAY)
                ).isoformat()
                compare = bool(body.get("compare", True))
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": f"bad request: {exc}"})
                return
            if not text:
                self._json(400, {"error": "empty message"})
                return
            self._json(200, backend(text, today, compare))

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Live demo of the trained model.")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="number format (auto: bfloat16 on a GPU or Apple MPS, float32 on CPU)",
    )
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if not args.adapter.exists():
        raise SystemExit(f"Adapter not found: {args.adapter}")

    backend = load_backend(args.model, args.adapter, args.device, dtype=args.dtype)
    server = HTTPServer(
        ("127.0.0.1", args.port), make_handler(backend, PAGE.read_text())
    )
    print(f"Ready. Open http://localhost:{args.port}  (Ctrl + C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
