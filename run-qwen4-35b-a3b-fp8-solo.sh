#!/bin/bash
# Serve Qwen/Qwen4-35B-A3B-FP8 (solo) with MTP-3 on the official vllm/vllm-openai:qwen4 image.
# VERIFIED 2026-12-05 on raven -- see custom_recipes/qwen4-35b-a3b-fp8.yaml.
# Once up, the OpenAI-compatible API is at http://localhost:8000/v1
#
# First time: ./run-qwen4-35b-a3b-fp8-solo.sh --setup   (downloads the ~60 GB model, then runs)
cd "$(dirname "${BASH_SOURCE[0]}")"
exec ./run-recipe.sh custom_recipes/qwen4-35b-a3b-fp8 --solo --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$@"
