#!/bin/bash
# movies of the two newer infinit paths (6940 is 14.9 ns, so a longer CV time axis)
cd "$(dirname "$0")"
PY=~/anaconda3/envs/test/bin/python
$PY make_movie.py 6181 --label "reactive"                                  && \
$PY make_movie.py 6940 --label "nonreactive, long (14.9 ns)" --tmax-ns 15
echo "exit $?" > out/render_new.done
