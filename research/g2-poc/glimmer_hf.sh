#!/bin/bash
# The glimmer track on HF Jobs: research/g2-poc/hf_jobs.sh with its target (DRY=1 stops before submitting).
exec bash "$(dirname "$0")/hf_jobs.sh" glimmer "$@"
