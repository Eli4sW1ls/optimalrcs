# Path movies, trypsin–benzamidine

One movie per TIS path: VMD scene on the left, CV panel on the right, all at the same playback speed.

| file | what |
|---|---|
| `make_movie.py` | driver: frame schedule, VMD render, CV panel (matplotlib), ffmpeg composition → `path_<n>.mp4` |
| `scene.tcl` | the VMD scene (representations, colours, cut-away, pocket waters, H-bonds, salt bridge) |
| `view.tcl` | the camera (pocket axis up, 5662's exit to the right), built on first use and reused by all movies |
| `render_all.sh` | renders 5662, 5818, 5848 one after another |
| `data/` (not in git) | `conf.gro`, `OP_npneq.py`, `infretis.toml`, `<n>_s20.xtc`, `<n>_cv.txt` |
| `out/<n>/` (not in git) | rendered frames, `run.tcl`, `vmd.log`; `out/<n>/test/` stills from `--test` |

## Data (workstation, `/home/simulations/trypsin_ben/new2026/movies/strip.sh`)

`infinit/<n>.xtc` (the exported path, 0.1 ps per frame, frames in path order) → `<n>_s20.xtc`: every 20th frame
(2 ps), `gmx trjconv -pbc mol -center -ur compact` (protein centred, molecules whole). `<n>_cv.txt`: step + the
first 21 columns of `load/<n>/order.txt` (λ and the OP_npneq scalar CVs). In VMD every frame is fitted on the core
C-alphas (OP_npneq's core, loops left out) onto `conf.gro`, so the camera stays still.

## Speed and smoothing

* Every movie plays at `--ps-per-s` (default 150) simulated ps per second of video at 25 fps, i.e. 3 strided
  frames per video frame. A slow path takes longer on screen: 5662 (1.17 ns) about 8 s, 5818 (7.67 ns) 51 s,
  5848 (7.25 ns) 48 s, plus 1 s / 2 s holds at start / end. The CV panel has one time axis (`--tmax-ns` 7.8) for all
  movies, so the path lengths can be compared directly.
* Smoothing: cartoon and surface average the coordinates over ±8 strided frames (`--smooth-prot`, ±16 ps), ligand,
  side chains and the contact lines over ±4 (`--smooth`, ±8 ps), waters over ±1 (they exchange too fast for more).
  The CV curves are running means over `--cv-window` (10 ps).

## Camera

Pocket axis (Asp189 CG → site point = ligand COM in `conf.gro`) points up, Asp189 at the bottom; screen right is the
sideways part of 5662's exit. 5818 leaves almost straight up the axis, 5662 and 5848 sideways to the right. The
protein residues more than `--cut` (2 Å) in front of the plane through the pocket axis are left out (cut-away).

## What is shown

* benzamidine: orange, heavy atoms
* green dashes: amidine N – Asp189 OD salt bridge (closest pair, drawn while < 4 Å)
* gray dashes: H-bonds (donor···acceptor heavy atoms, D–H···A with H···A ≤ 3.4 Å, 35°) with the ligand or the
  Asp189 side chain as one partner, the other a key residue or a shown water
* blue waters: inside the S1 pocket, a cylinder of radius 4 Å around the pocket axis from 4.5 Å below to 2 Å above
  the site point (`--pocket`). Along 5662 about 2 while bound, 6–7 once the ligand has left. (The panel's `w_site`
  is OP_npneq's smooth count within 5.5 Å of the site point, a wider region.)
* aqua waters: bridging, oxygen within 3.4 Å of an amidine N and of an Asp189 OD (as `w_bridge` in the panel)
* tan / lavender cartoon: loops 187–194 (Asp189) and 215–221 (Trp215–Gly216)
* side chains: Asp189, Ser190, Gln192, Ser195, His57, and the Gly219 backbone. Selected by atom index: VMD merges
  the insertion residues 184A/184 and 188A/188 (same resid and name) into one `residue`, so VMD residue numbers are
  off by up to 2 against MDAnalysis.

## Renderers

`--renderer TachyonLOptiXInternal` (default, GPU, about 1 s per frame, AO and shadows), `TachyonInternal` (CPU,
same look, about 2 min per frame at 1080²), `Tachyon` (external `tachyon` binary, writes `.dat` scenes; set
`-aasamples` etc. in `scene.tcl`), `snapshot` (OpenGL window, fast, no ray tracing).

VMD 2.0a quirks met here (documented in `scene.tcl`): the scene must run as an `-e` script, not `source`d, or
OptiX gets an empty scene graph; `display resize` ends an `-e` script in text mode, so the size goes through
`vmd -size`.

## Usage

```
python make_movie.py 5662 --label "reactive, fast" --test 6    # 6 stills in out/5662/test/
python make_movie.py 5662 --label "reactive, fast"             # path_5662.mp4
rm view.tcl                                                    # to rebuild the camera (from the next path rendered)
```
