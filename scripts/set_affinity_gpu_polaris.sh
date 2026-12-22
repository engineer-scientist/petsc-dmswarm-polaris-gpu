#!/bin/bash
export CUDA_VISIBLE_DEVICES=$((3 - PMI_LOCAL_RANK))
exec "$@"
