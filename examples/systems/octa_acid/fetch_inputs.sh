#!/bin/bash
# Download the published GROMACS inputs of Rizzi, Bonati, Ansari & Parrinello, Nat. Commun. 12, 93 (2021)
# (PLUMED-NEST plumID:20.025; the same files were used by Debnath & Parrinello, arXiv:2111.07300) and unpack one
# host-guest system into source/<SYSTEM>/.  The archive has no license file, so it is fetched, not committed.
#   ./fetch_inputs.sh [OAH_G4]        # any of OAH_G1..G6, OAMe_G1..G6, OAH_alone, OAMe_alone
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SYS="${1:-OAH_G4}"
URL=https://github.com/valeriorizzi/Deep-LDA_LigandBinding_SAMPL5/archive/refs/heads/main.zip
mkdir -p "$HERE/source"; cd "$HERE/source"
[ -f rizzi_sampl5.zip ] || curl -sSL -o rizzi_sampl5.zip "$URL"
unzip -oq rizzi_sampl5.zip "Deep-LDA_LigandBinding_SAMPL5-main/$SYS/*" "Deep-LDA_LigandBinding_SAMPL5-main/README.txt" -x '*.pt'
rm -rf "$SYS"; mv "Deep-LDA_LigandBinding_SAMPL5-main/$SYS" "$SYS"
mv Deep-LDA_LigandBinding_SAMPL5-main/README.txt README_rizzi.txt; rmdir Deep-LDA_LigandBinding_SAMPL5-main
ls "$SYS"
