#!/bin/bash
# Serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 (solo) with DFlash-15 on vllm/vllm-openai:muse-glimmer-15.
# See custom_recipes/muse-glimmer-1.5-30b-nvfp4-solo.yaml. API: http://localhost:8000/v1
#
# First time: ./hf-download.sh meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant ; then ./run-muse-glimmer-1.5-30b-nvfp4-solo.sh --setup
cd "$(dirname "${BASH_SOURCE[0]}")"
exec ./run-recipe.sh custom_recipes/muse-glimmer-1.5-30b-nvfp4-solo --solo --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 "$@"
