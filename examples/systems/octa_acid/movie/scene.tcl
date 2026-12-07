# VMD scene for the OAH-G5 path movies. make_movie.py writes the parameters below in front of this file (run.tcl)
# and runs   vmd [-dispdev text] -size W H -e run.tcl
# Do not `source` this file and do not call `display resize` in text mode: VMD only builds the representations
# between top-level commands of an -e script (a sourced scene renders empty frames with OptiX), and `display
# resize` silently ends an -e script (see ../../trypsin/movie/scene.tcl).
#
# Parameters (set in run.tcl):
#   gro xtc selfile outdir framefile  host-frame trajectory (A; origin v1, z = host axis, guest leaves to +x),
#                                     per-frame selections, output folder, video frame -> strided frame list
#   renderer W H ext                  snapshot (OpenGL window, GLSL), TachyonLOptiXInternal (GPU), TachyonInternal (CPU),
#                                     Tachyon (external tachyon binary)
#   smooth                            coordinate smoothing (strided frames each side); waters get min(1, smooth)
#   span center_x center_z cut       view width (A), centre (A, host frame; empty: VIEW from selfile), cut-away depth (A)

# ------------------------------------------------------------------------------------------------ load
mol new $gro type gro waitfor all
mol addfile $xtc type xtc waitfor all
set mid [molinfo top]
animate delete beg 0 end 0 $mid                    ;# frame 0 was the .gro (= strided frame 0): drop it
set nf [molinfo $mid get numframes]
source $selfile
puts "MOVIE) $nf frames, selections for $NSEL"

# ----------------------------------------------------------------------------------------------- colours
color Display Background white
color change rgb 3  0.922 0.408 0.204   ;# orange  #eb6834  guest carbons
color change rgb 0  0.122 0.227 0.576   ;# navy    #1f3a93  ammonium N
color change rgb 10 0.165 0.471 0.839   ;# blue    #2a78d6  deep-cavity waters
color change rgb 7  0.106 0.686 0.478   ;# aqua    #1baf7a  interface waters
color change rgb 15 0.612 0.765 0.937   ;# pale    #9cc3ef  other bowl waters
color change rgb 4  0.878 0.631 0.000   ;# gold    #e0a100  host atoms touching the guest
color change rgb 19 0.000 0.514 0.000   ;# green   #008300  N - carboxylate contact
color change rgb 11 0.557 0.267 0.678   ;# purple  #8e44ad  Na+
color change rgb 6  0.790 0.776 0.741   ;# warm silver      host carbons, ghost surface
color change rgb 1  0.890 0.286 0.282   ;# red     #e34948  host oxygens
color change rgb 17 0.950 0.950 0.950   ;# off-white        water H (colour 8 stays pure white: the background)
color Name C 6
color Name O 1
color Name H 17

# --------------------------------------------------------------------------------------------- materials
material add SurfGhost copy Transparent
material change opacity  SurfGhost 0.12
material change diffuse  SurfGhost 0.70
material change specular SurfGhost 0.05
material change ambient  SurfGhost 0.10
material change transmode SurfGhost [expr {$renderer eq "snapshot" ? 0 : 1}]
material change opacity AOChalky 1.0
material add SoftShiny copy AOShiny
material change specular SoftShiny 0.35
material change shininess SoftShiny 0.55

display projection Orthographic
display depthcue off
display shadows on
display ambientocclusion on
display aoambient 0.8
display aodirect 0.4
# GLSL: per-pixel lighting and real (blended) transparency. It needs an on-screen window: with the off-screen
# pbuffer (-dispdev openglpbuffer) VMD 2.0a segfaults in GLSL mode, and the default mode stipples transparency.
if {$renderer eq "snapshot"} { catch {display rendermode GLSL} }
axes location off

# ------------------------------------------------------------------------------------------------- view
# screen x = host x (exit direction), screen y = host z (axis up), viewer at -y (screen z = -host y).
# Centre and span (A) from VIEW (fitted to the path by make_movie.py) unless given; the orthographic view shows
# 2 / zoom A across (VMD screen height 2 units at scale 1... calibrated: SPAN_PER_ZOOM)
set SPAN_PER_ZOOM 2.57
lassign $VIEW vcx vcz vspan
if {$center_x eq ""} { set center_x $vcx; set center_z $vcz }
if {$span eq ""} { set span $vspan }
set zoom [expr {$SPAN_PER_ZOOM / $span}]
puts "MOVIE) view centre x $center_x z $center_z, span $span A"
molinfo $mid set center_matrix [list [list [list 1 0 0 [expr {-$center_x}]] {0 1 0 0} [list 0 0 1 [expr {-$center_z}]] {0 0 0 1}]]
molinfo $mid set rotate_matrix [list {{1 0 0 0} {0 0 1 0} {0 -1 0 0} {0 0 0 1}}]
molinfo $mid set scale_matrix  [list [list [list $zoom 0 0 0] [list 0 $zoom 0 0] [list 0 0 $zoom 0] {0 0 0 1}]]
molinfo $mid set global_matrix [list {{1 0 0 0} {0 1 0 0} {0 0 1 0} {0 0 0 1}}]

# ------------------------------------------------------------------------------------------ representations
mol delrep 0 $mid
proc addrep {style color sel material sm {upd 0}} {
    global mid
    mol representation $style
    mol color {*}$color
    mol selection $sel
    mol material $material
    mol addrep $mid
    set r [expr {[molinfo $mid get numreps] - 1}]
    mol smoothrep $mid $r $sm
    if {$upd} { mol selupdate $r $mid 1 }
    if {$sm > 1} { lappend ::SMOOTHED $r }
    return $r
}
set host "index $HOST_FIRST to $HOST_LAST"
set SMOOTHED {}
if {![info exists TAIL0]} { set TAIL0 $NSEL }
set wl [expr {min(1, $smooth)}]
# host: the half behind the plane through the axis as sticks, the front half only as a ghost surface (cut-away);
# host heavy atoms within 0.45 nm of a guest heavy atom (the n_contact pairs) in gold
addrep "Licorice 0.17 16 16" "Name" "$host and not hydrogen and y > -$cut" AOChalky $smooth 1
addrep "QuickSurf 0.9 0.6 1.0 1.0" "ColorID 6" "$host and y < -$cut" SurfGhost $smooth 1
set R(contact) [addrep "Licorice 0.25 16 16" "ColorID 4" "none" AOChalky $smooth]
# guest: carbons orange sticks, the ammonium N a navy ball
addrep "Licorice 0.30 24 24" "ColorID 3" "index $GUEST_HEAVY" SoftShiny $smooth
addrep "VDW 0.50 24" "ColorID 0" "index $GUEST_N" SoftShiny $smooth
# waters and ions (selections from make_movie.py, per frame)
set R(deep) [addrep "CPK 1.3 0.35 20 12" "ColorID 10" "none" SoftShiny $wl]
set R(gap)  [addrep "CPK 1.3 0.35 20 12" "ColorID 7"  "none" SoftShiny $wl]
set R(bowl) [addrep "CPK 1.1 0.30 20 12" "ColorID 15" "none" SoftShiny $wl]
set R(na)   [addrep "VDW 0.75 24" "ColorID 11" "none" SoftShiny $smooth]

# ------------------------------------------------------------------------------------- per-frame drawing
set dyn_ids {}
proc dashes {pa pb n r} {
    global mid dyn_ids
    for {set i 0} {$i < $n} {incr i} {
        set t0 [expr {(2.0 * $i) / (2 * $n - 1)}]; set t1 [expr {(2.0 * $i + 1) / (2 * $n - 1)}]
        set p0 [vecadd $pa [vecscale $t0 [vecsub $pb $pa]]]; set p1 [vecadd $pa [vecscale $t1 [vecsub $pb $pa]]]
        lappend dyn_ids [graphics $mid cylinder $p0 $p1 radius $r resolution 12 filled yes]
    }
}
proc setsel {key f} {
    global S R mid
    set s $S($key,$f)
    mol modselect $R($key) $mid [expr {[llength $s] ? "index $s" : "none"}]
}
proc draw_frame {f} {
    global S mid dyn_ids TAIL0 SMOOTHED smooth
    # slow-motion ending (every frame loaded): smooth over +-1 frame only, so the fast rebinding is not averaged out
    foreach r $SMOOTHED { mol smoothrep $mid $r [expr {$f >= $TAIL0 ? 1 : $smooth}] }
    foreach id $dyn_ids { graphics $mid delete $id }
    set dyn_ids {}
    foreach key {deep gap bowl contact na} { setsel $key $f }
    graphics $mid material AOChalky
    graphics $mid color 19
    foreach seg $S(sb,$f) {
        dashes [lrange $seg 0 2] [lrange $seg 3 5] 4 0.10
    }
}

# ------------------------------------------------------------------------------------------------ render
set fh [open $framefile r]; set frames [split [string trim [read $fh]]]; close $fh
set k 0
set tstart [clock seconds]
foreach f $frames {
    animate goto $f
    draw_frame $f
    set outfile [format "%s/f_%05d.%s" $outdir $k $ext]
    if {$renderer eq "Tachyon"} {
        render Tachyon $outfile.dat "tachyon -aasamples 16 -add_skylight 0.8 -res $W $H %s -format PNG -o $outfile"
        file delete $outfile.dat
    } else {
        display update
        render $renderer $outfile
    }
    incr k
    if {$k % 50 == 0} { puts "MOVIE) rendered $k / [llength $frames]  ([expr {[clock seconds] - $tstart}] s)" }
}
puts "MOVIE) done $k frames"
quit
