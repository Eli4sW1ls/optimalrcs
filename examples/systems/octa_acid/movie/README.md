# Path movies, OAH–G5

One movie per TIS path: VMD scene on the left, CV panel on the right, all at the same playback speed. Same layout
as `../../trypsin/movie/`.

| file | what |
|---|---|
| `make_movie.py` | driver: preparation (host frame, selections), frame schedule, VMD render, CV panel (matplotlib), ffmpeg → `path_<n>.mp4` |
| `scene.tcl` | the VMD scene (colours, materials, cut-away, per-frame selections, N⁺–carboxylate dashes) |
| `render_all.sh` | renders 941, 866, 1015 one after another (extra arguments are passed on) |
| `data/` (not in git) | `<n>_s16.gro/.xtc` (host frame, every 16th frame), `<n>_s16_sel.tcl` (per-frame selections, view) |
| `out/<n>/` (not in git) | rendered frames, `run.tcl`, `vmd.log`; `out/<n>/test/` stills from `--test` |

## Input

`<run>/<n>.xtc` (`--run`, default `runs/g5_tis/old_infinit_lamA007`, the λ_A 0.07 run; the λ_A 0.035 run is
`runs/g5_tis/infinit`): the exported path (every frame, 0.1 ps, path order; xtc frame k = `order.txt` row k,
checked) and `load/<n>/order.txt` (the 47 `oa_orderp` G5 CVs, used at full resolution for the panel).

## Preparation (`data/`, cached; `--prep` to redo)

Every `--stride` (16 = 1.6 ps) frame: host made whole, guest, waters and Na⁺ at their minimum image next to the
host, frame fitted onto the host template (oa_orderp's host frame: origin v1, z = host axis), then turned about the
axis so that the guest leaves to the right (its azimuth where it last crosses d_site = 1.0 nm; for an A→A path where
it first crosses it on the way out). The camera looks along
the host frame's +y with the axis up; the view (centre, width) is fitted per path to the guest's range.

Per frame, with the oa_orderp definitions, each smoothed by a majority vote over ±2 frames (no flicker):

* **deep-cavity waters** (blue): O inside the n_deep region (ρ < 0.35 nm, −0.25 < z < 0.30 nm above v1)
* **interface waters** (aqua): inside the host (ρ < 0.55 nm, up to the rim) and within 0.45 nm of a guest heavy
  atom (the n_gap waters), not deep
* **other bowl waters** (pale blue): rest of the n_bowl region (ρ < 0.45 nm, up to the rim)
* **contacts** (gold sticks): host heavy atoms within 0.45 nm of a guest heavy atom (the n_contact pairs)
* **N⁺–carboxylate** (green dashes): host carboxyl C within 0.55 nm of the ammonium N (as n_n_rim, all 8
  carboxylates), dash to the nearer O, at the smoothed positions
* **Na⁺** (purple): within 0.6 nm of a rim carboxyl C (as n_na_rim)

## Speed and smoothing

* All movies play at `--ps-per-s` 80 simulated ps per video second (25 fps, 2 strided frames per video frame), shown
  as "1 s of video = 80 ps", with the path clock and a progress bar on the common time axis (`--tmax-ns` 4.5).
  941 (1.00 ns) 15.5 s, 866 (1.14 ns) 17.3 s, 1015 (4.46 ns) 58.7 s including the 1 s / 2 s holds; `--max-s` 60
  refuses longer movies.
* VMD averages the coordinates of guest, host, Na⁺ over ±4 strided frames (`--smooth`, ±6.4 ps), waters over ±1.
  The panel curves are centred running means over `--cv-window` (10 ps) whose window shrinks at the path ends, so
  the end values are exact.
* Slow-motion ending (`--tail-ps`, default 10 ps for paths that end in A, else 0): the fall back into A takes only
  ~2 ps, so it is lost at stride 16 and under the ±6.4 ps smoothing. The last `--tail-ps` are loaded at every frame
  (data/`<n>_s16_t<rows>.*`), played `--slow` (10) times slower ("slow motion ×10" in the panel) and smoothed over
  ±1 frame only.

## Panel

λ = d_site with A and B; waters (n_deep, n_gap, n_bowl); guest–host contacts (n_contact); distances of N⁺ to the
nearest host carboxyl C (d_n_coo, contact band < 0.55 nm) and to the nearest Na⁺ (d_na); head orientation cos_head.

## Renderers

`--renderer snapshot` (default): OpenGL in a VMD window in GLSL mode (per-pixel lighting, blended transparency),
about 0.1 s per frame; the window must fit on the screen, hence `--size 1000` (1840×1000 movies on a 1920×1080
display). The off-screen pbuffer (`-dispdev openglpbuffer`) would allow any size, but VMD 2.0a segfaults there in
GLSL mode and stipples the transparency without it.

Ray traced, with ambient occlusion and shadows (the AO materials then show their full effect):
`--renderer TachyonLOptiXInternal --size 1080` (GPU, about 1.2 s per frame at 1080², ~45 min for all three),
`TachyonInternal` (CPU), `Tachyon` (external binary; `-aasamples` etc. in `scene.tcl`).

## Usage

```
python make_movie.py 866 --label "reactive, direct" --test 6     # 6 stills in out/866/test/
python make_movie.py 866 --label "reactive, direct"              # path_866.mp4
./render_all.sh                                                  # all three
python make_movie.py 379 --run ../runs/g5_tis/infinit --label "λ_A 0.035 run, A→A (λ_max 1.16)"   # new run
./render_all.sh --renderer TachyonLOptiXInternal --size 1080     # all three, ray traced
```
