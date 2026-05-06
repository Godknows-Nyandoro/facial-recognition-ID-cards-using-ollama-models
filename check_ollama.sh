#!/usr/bin/env bash
# Quick connectivity + model check for the Ollama host.
set -u
HOST="${1:-http://165.245.132.151:11434}"
echo "Pinging $HOST ..."
curl -sS --max-time 8 "$HOST/api/tags" | python3 -m json.tool || {
  echo
  echo "Could not reach $HOST."
  echo "On the Ollama server, expose it on the LAN:"
  echo "  OLLAMA_HOST=0.0.0.0:11434 ollama serve"
  echo "And confirm a vision model is pulled, e.g.:"
  echo "  ollama pull qwen2.5vl:7b"
  exit 1
}
