# VMD scene for the trypsin-benzamidine path movies. make_movie.py writes the parameters below in front of this
# file (run.tcl) and runs   vmd -dispdev text -size W H -e run.tcl
# Do not `source` this file and do not call `display resize` in text mode: VMD only builds the representations
# between top-level commands of an -e script (a sourced scene renders empty frames), and `display resize`
# silently ends an -e script.
#
# Parameters (set in run.tcl):
#   gro xtc outdir framefile        structure, strided path, output folder, video-frame -> molecule-frame list
#   renderer W H ext                 TachyonLOptiXInternal (GPU), TachyonInternal (CPU), Tachyon (external
#                                    tachyon binary) or snapshot (OpenGL window, run without -dispdev text)
#   smooth smooth_prot               smoothing windows (strided frames each side): ligand, side chains, contact
#                                    lines / protein cartoon and surface. Waters get min(1, smooth).
#   viewfile exitframe               camera: read viewfile, or build it (pocket axis up, exit at exitframe right)
#   core benheavy amN od cg          atom indices: core C-alphas (fit), BEN heavy atoms, amidine N, Asp189 OD1/2, CG
#   L1 L2 keyatoms glyatoms aspside  atom indices: loops 187-194 / 215-221, side chains of Asp189 Ser190 Gln192
#                                    Ser195 His57, Gly219 backbone, Asp189 side chain (VMD merges 184A/184 and
#                                    188A/188 into one `residue`, so residue numbers are not used)
#   zoom cut                         scale of the view; protein residues more than `cut` A in front of the pocket
#                                    axis are left out (cut-away)
#   pocket_r pocket_top pocket_bot   S1 pocket for the waters: within pocket_r of the pocket axis, from pocket_bot
#                                    below to pocket_top above the site point (A, along the axis)

# ------------------------------------------------------------------------------------------------ load + fit
mol new $gro type gro waitfor all
mol addfile $xtc type xtc waitfor all
set nf [molinfo top get numframes]
set mid [molinfo top]
puts "MOVIE) $nf frames (frame 0 = conf.gro)"

set ref [atomselect top "index $core" frame 0]
set cmp [atomselect top "index $core"]
set all [atomselect top all]
for {set f 1} {$f < $nf} {incr f} {
    $cmp frame $f; $all frame $f
    $all move [measure fit $cmp $ref]
}
puts "MOVIE) fitted"

# --------------------------------------------------------------------------- smoothed per-frame geometry
proc smooth_list {lst w} {
    # moving average of a list of 3-vectors, window +-w (shrinks at the ends)
    set n [llength $lst]; set out {}
    for {set i 0} {$i < $n} {incr i} {
        set a [expr {max(0, $i - $w)}]; set b [expr {min($n - 1, $i + $w)}]
        set s {0 0 0}
        for {set j $a} {$j <= $b} {incr j} { set s [vecadd $s [lindex $lst $j]] }
        lappend out [vecscale [expr {1.0 / ($b - $a + 1)}] $s]
    }
    return $out
}
proc avgpos {i f w} {
    # position of atom i averaged over frames f-w .. f+w (the same window as the smoothed representations)
    global nf mid
    set s [atomselect $mid "index $i"]
    set a [expr {max(1, $f - $w)}]; set b [expr {min($nf - 1, $f + $w)}]
    set p {0 0 0}
    for {set k $a} {$k <= $b} {incr k} { $s frame $k; set p [vecadd $p [lindex [$s get {x y z}] 0]] }
    $s delete
    return [vecscale [expr {1.0 / ($b - $a + 1)}] $p]
}
set selc [atomselect top "index $benheavy"]
set selN1 [atomselect top "index [lindex $amN 0]"]
set selN2 [atomselect top "index [lindex $amN 1]"]
set selO1 [atomselect top "index [lindex $od 0]"]
set selO2 [atomselect top "index [lindex $od 1]"]
foreach v {com n1 n2 o1 o2} { set raw($v) {} }
for {set f 0} {$f < $nf} {incr f} {
    foreach s [list $selc $selN1 $selN2 $selO1 $selO2] { $s frame $f }
    lappend raw(com) [measure center $selc weight mass]
    lappend raw(n1) [lindex [$selN1 get {x y z}] 0]
    lappend raw(n2) [lindex [$selN2 get {x y z}] 0]
    lappend raw(o1) [lindex [$selO1 get {x y z}] 0]
    lappend raw(o2) [lindex [$selO2 get {x y z}] 0]
}
foreach v {n1 n2 o1 o2} { set sm($v) [smooth_list $raw($v) $smooth] }
set site [lindex $raw(com) 0]                      ;# bound pose in conf.gro = the site point (fitted frame)
set cgpos [lindex [[atomselect top "index $cg" frame 0] get {x y z}] 0]
set axis [vecnorm [vecsub $site $cgpos]]           ;# pocket axis: Asp189 CG -> site point, out of the pocket
lassign $site sx sy sz
lassign $axis ax ay az
puts "MOVIE) site point $site, pocket axis $axis"

# ----------------------------------------------------------------------------------------------- colours
color Display Background white
color change rgb 0  0.165 0.471 0.839   ;# blue    #2a78d6  waters in the S1 pocket
color change rgb 10 0.106 0.686 0.478   ;# aqua    #1baf7a  waters bridging amidine and Asp189
color change rgb 3  0.922 0.408 0.204   ;# orange  #eb6834  benzamidine
color change rgb 7  0.000 0.514 0.000   ;# green   #008300  amidine-Asp189 salt bridge
color change rgb 6  0.840 0.850 0.870   ;# silver           protein
color change rgb 22 0.890 0.760 0.560   ;# tan              loop 187-194 (Asp189 loop)
color change rgb 27 0.740 0.700 0.900   ;# lavender         loop 215-221 (Trp215/Gly216)
color change rgb 2  0.330 0.330 0.330   ;# gray             H-bonds, side-chain carbons
color change rgb 23 0.200 0.300 0.800   ;# element N
color change rgb 1  0.890 0.286 0.282   ;# element O        #e34948
color Name C 2
color Name N 23
color Name O 1
color Name H 8
color Name S 4

# --------------------------------------------------------------------------------------------- materials
material add SurfGhost copy Transparent
material change opacity  SurfGhost 0.14
material change diffuse  SurfGhost 0.70
material change specular SurfGhost 0.05
material change ambient  SurfGhost 0.00
material change transmode SurfGhost 1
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
axes location off

# ------------------------------------------------------------------------------------------------- view
# y (screen up) = pocket axis, x (screen right) = the sideways part of the exit at exitframe, z towards the viewer
# chosen on the side away from the protein centre. Centre: above the site, a bit towards the exit.
mol delrep 0 top
if {[file exists $viewfile]} {
    source $viewfile
    puts "MOVIE) view from $viewfile"
} else {
    set ex [vecsub [lindex $raw(com) $exitframe] $site]
    set xv [vecnorm [vecsub $ex [vecscale [vecdot $ex $axis] $axis]]]
    set zv [veccross $xv $axis]
    set pc [measure center [atomselect top "protein and name CA" frame 0]]
    if {[vecdot [vecsub $pc $site] $zv] > 0} { set xv [vecscale -1 $xv]; set zv [vecscale -1 $zv] }
    set c [vecadd $site [vecadd [vecscale 5.0 $axis] [vecscale 4.0 $xv]]]
    lassign $c cx cy cz
    set V(center) [list [list 1 0 0 [expr {-$cx}]] [list 0 1 0 [expr {-$cy}]] [list 0 0 1 [expr {-$cz}]] {0 0 0 1}]
    set V(rotate) [list [concat $xv 0] [concat $axis 0] [concat $zv 0] {0 0 0 1}]
    set V(scale)  [list [list $zoom 0 0 0] [list 0 $zoom 0 0] [list 0 0 $zoom 0] {0 0 0 1}]
    set V(cutn)   $zv
    set fh [open $viewfile w]
    foreach k {center rotate scale cutn} { puts $fh "set V($k) {$V($k)}" }
    close $fh
    puts "MOVIE) view written to $viewfile"
}
molinfo $mid set center_matrix [list $V(center)]
molinfo $mid set rotate_matrix [list $V(rotate)]
molinfo $mid set scale_matrix  [list $V(scale)]
molinfo $mid set global_matrix [list {{1 0 0 0} {0 1 0 0} {0 0 1 0} {0 0 0 1}}]

# ------------------------------------------------------------------------------------------ representations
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
    return $r
}
# cut-away (ray tracers ignore clip planes): leave out the protein residues in front of the plane through the
# pocket axis. The frames are fitted onto conf.gro, so a selection on the current coordinates holds for all frames.
lassign $V(cutn) nx ny nz
set behind "same residue as ((x-$sx)*$nx + (y-$sy)*$ny + (z-$sz)*$nz < $cut)"
# S1 pocket waters: oxygen inside a cylinder around the pocket axis (radius pocket_r, from pocket_bot below to
# pocket_top above the site point); bridging waters: oxygen within 3.4 A of an amidine N and of an Asp189 OD
set along "((x-$sx)*$ax + (y-$sy)*$ay + (z-$sz)*$az)"
set r2 "(sqr(x-$sx) + sqr(y-$sy) + sqr(z-$sz) - sqr($along))"
set bridge "water and same residue as (name OH2 and within 3.4 of index $amN and within 3.4 of index $od)"
set pocket "water and same residue as (name OH2 and $along > -$pocket_bot and $along < $pocket_top and $r2 < [expr {$pocket_r * $pocket_r}]) and not ($bridge)"
set wl [expr {min(1, $smooth)}]

addrep "NewCartoon 0.28 20 4.1 0" "ColorID 6"  "protein and not index $L1 $L2 and $behind" AOChalky $smooth_prot
addrep "NewCartoon 0.28 20 4.1 0" "ColorID 22" "protein and index $L1 and $behind" AOChalky $smooth_prot
addrep "NewCartoon 0.28 20 4.1 0" "ColorID 27" "protein and index $L2 and $behind" AOChalky $smooth_prot
addrep "QuickSurf 1.0 0.7 1.0 1.0" "ColorID 6" "protein and $behind" SurfGhost $smooth_prot
addrep "Licorice 0.20 16 16" "Name" "index $keyatoms" AOChalky $smooth
addrep "Licorice 0.20 16 16" "Name" "index $glyatoms" AOChalky $smooth
addrep "Licorice 0.34 24 24" "ColorID 3" "index $benheavy" SoftShiny $smooth
addrep "CPK 1.5 0.35 24 16" "ColorID 0"  $pocket SoftShiny $wl 1
addrep "CPK 1.5 0.35 24 16" "ColorID 10" $bridge SoftShiny $wl 1

# H-bonds drawn per frame as dashes between the heavy atoms (the HBonds representation turns into springs in the
# ray tracers): only those with the ligand or the Asp189 side chain as one partner, the other partner the ligand,
# a key residue or a shown water
set hbsel [atomselect $mid "resname BEN or same residue as index $keyatoms $glyatoms or ($pocket) or ($bridge)"]
foreach i [concat $benheavy $amN $aspside] { set isanchor($i) 1 }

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
proc draw_frame {f} {
    global sm dyn_ids mid hbsel isanchor smooth amN od
    foreach id $dyn_ids { graphics $mid delete $id }
    set dyn_ids {}
    graphics $mid material AOChalky
    # salt bridge: closest amidine N - Asp189 OD pair, green dashes while < 4 A
    set best 1e9
    foreach n {n1 n2} { foreach o {o1 o2} {
        set a [lindex $sm($n) $f]; set b [lindex $sm($o) $f]
        set dd [veclength [vecsub $a $b]]
        if {$dd < $best} { set best $dd; set pa $a; set pb $b }
    }}
    if {$best < 4.0} { graphics $mid color 7; dashes $pa $pb 4 0.11 }
    # other H-bonds (donor ... acceptor heavy atoms), gray dashes, at the smoothed positions
    $hbsel frame $f; $hbsel update
    lassign [measure hbonds 3.4 35 $hbsel] don acc hyd
    graphics $mid color 2
    set done {}
    foreach D $don A $acc {
        if {![info exists isanchor($D)] && ![info exists isanchor($A)]} continue
        set key [lsort -integer [list $D $A]]
        if {[lsearch $done $key] >= 0} continue
        lappend done $key
        # amidine N - Asp189 OD: that is the salt bridge, drawn green
        if {([lsearch $amN $D] >= 0 && [lsearch $od $A] >= 0) || ([lsearch $amN $A] >= 0 && [lsearch $od $D] >= 0)} continue
        dashes [avgpos $D $f $smooth] [avgpos $A $f $smooth] 3 0.065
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
        render $renderer $outfile
    }
    incr k
    if {$k % 25 == 0} { puts "MOVIE) rendered $k / [llength $frames]  ([expr {[clock seconds] - $tstart}] s)" }
}
puts "MOVIE) done $k frames"
quit
