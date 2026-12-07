#!/bin/bash
# render the three movies one after another (about 2 GB RAM each, OptiX on the GPU)
cd "$(dirname "$0")"
PY=~/anaconda3/envs/test/bin/python
$PY make_movie.py 5662 --label "reactive, fast"      && \
$PY make_movie.py 5818 --label "reactive, slow"      && \
$PY make_movie.py 5848 --label "nonreactive, back to A"
echo "exit $?" > out/render_all.done
