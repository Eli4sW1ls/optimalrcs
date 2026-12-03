#!/bin/bash
# render the three OAH-G5 movies one after another (OpenGL window; add --renderer TachyonLOptiXInternal --size 1080
# for the ray-traced version)
cd "$(dirname "$0")"
PY=~/anaconda3/envs/test/bin/python
$PY make_movie.py 941  --label "reactive, direct" "$@"           && \
$PY make_movie.py 866  --label "reactive, direct" "$@"           && \
$PY make_movie.py 1015 --label "reactive, 3 ns on the rim" "$@"
echo "exit $?" > out/render_all.done
