"""OpenAI-compatible API server using only the Python standard library.

    python scripts/serve_api.py --checkpoint checkpoints/sft.pt --tokenizer byte

Endpoints:
    GET  /health                  -> {"status": "ok", ...}
    POST /v1/chat/completions     -> OpenAI-shaped chat response
    POST /v1/completions          -> OpenAI-shaped completion response

No web framework, no API key theatre: this is a local learning server.
Put a real gateway, auth and rate limits in front before exposing it.
"""

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import load_tokenizer  # noqa: E402

import torch  # noqa: E402

from model_from_scratch import load_checkpoint, render_chat  # noqa: E402


def build_chat_response(text: str, model_name: str, finish_reason: str) -> dict:
    """OpenAI-shaped chat completion object (pure function, unit-tested)."""
    return {
        "id": f"chatcmpl-{int(time.time())}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop" if finish_reason == "stop" else "length",
            }
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="byte")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-name", default="aksharmind")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    model, info = load_checkpoint(args.checkpoint, device=args.device)
    stop_id = tokenizer.token_id("<|im_end|>")

    def generate(prompt_ids: list[int], max_new: int, temperature: float) -> tuple[str, str]:
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)
        out, finish = model.generate(
            idx, max_new_tokens=max_new, temperature=temperature,
            eos_token_id=stop_id,
        )
        new_ids = out[0, len(prompt_ids):].tolist()
        if new_ids and new_ids[-1] == stop_id:
            new_ids = new_ids[:-1]
        return tokenizer.decode(new_ids), finish

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json({"status": "ok", "model": args.model_name,
                                 "checkpoint_step": info.get("step")})
            elif self.path == "/v1/models":
                self._send_json({"object": "list",
                                 "data": [{"id": args.model_name, "object": "model"}]})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
                max_new = int(payload.get("max_tokens", 128))
                temperature = float(payload.get("temperature", 0.7))
                if self.path == "/v1/chat/completions":
                    text = render_chat(payload["messages"], add_generation_prompt=True)
                    prompt_ids = tokenizer.encode_with_specials(text)
                    reply, finish = generate(prompt_ids, max_new, temperature)
                    self._send_json(build_chat_response(reply, args.model_name, finish))
                elif self.path == "/v1/completions":
                    prompt_ids = tokenizer.encode(str(payload["prompt"]))
                    reply, finish = generate(prompt_ids, max_new, temperature)
                    self._send_json({
                        "id": f"cmpl-{int(time.time())}", "object": "text_completion",
                        "created": int(time.time()), "model": args.model_name,
                        "choices": [{"index": 0, "text": reply,
                                     "finish_reason": finish}],
                    })
                else:
                    self._send_json({"error": "not found"}, 404)
            except Exception as exc:  # report, never crash the server loop
                self._send_json({"error": str(exc)}, 400)

        def log_message(self, *a) -> None:  # keep console clean
            pass

    server = HTTPServer((args.host, args.port), Handler)
    print(f"AksharMind API on http://{args.host}:{args.port} "
          f"(POST /v1/chat/completions, GET /health)")
    server.serve_forever()


if __name__ == "__main__":
    main()
