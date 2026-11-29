# Target width in points (1 mm = 2.835 pt):
#   Sub-split (56-60 x 35 mm): 160,100   | Full right col (83 x 32 mm): 235,92
#   Full left col (100 x 35 mm): 285,98  | Full A4 span (190 x 45 mm): 538,128
set terminal svg size 285,92 font "IBM Plex Sans,7.0" enhanced
set monochrome
set output "qwen36-typst-paired-20261129-r06.svg"
set border 3 lw 0.6 lc rgb "black"
set tics nomirror out scale 0.45 font ",5.3"
set xtics offset 0, 0.35
set ytics offset 0.40, 0
set xlabel offset 0, 0.65
set ylabel offset 1.40, 0
# Tight default margins (L, R, B, T in char units); widen L/R only if ticks/labels clip
set margins 4.8, 1.2, 2.3, 0.4
set style fill pattern 4 border lc rgb "black"
set style textbox opaque noborder margins 0.6,0.35
set style line 1 lw 1.15 dt 1 lc rgb "black"
set style line 2 lw 0.85 dt 2 lc rgb "black"
set style line 3 lw 1.10 dt 4 lc rgb "black"
set style line 4 lw 0.85 dt 3 lc rgb "black"
set key right top spacing 0.88 samplen 1.1 font ",4.8" nobox

unset key
set margins 11.4,1.4,1.8,1.7
set border 1
set xrange [-13:19]
set yrange [0.5:3.65]
set xtics ("10" -10,"5" -5,"0" 0,"5" 5,"10" 10,"15" 15)
set ytics ("Baseline → A" 3,"A → B" 2,"Baseline → B" 1) scale 0 offset 0,0 font ",6.8"
set arrow from 0,0.5 to 0,3.5 nohead lw 0.6
set label "Lost text renders" at -6.2,3.85 center
set label "Gained text renders" at 8.5,3.85 center
set arrow from -7,3 to 0,3 nohead dt 3 lw 1.2
set arrow from 0,3 to 11,3 nohead lw 1.2
set label "" at -7,3 point pt 6 ps .65
set label "7" at -7.85,3 right
set label "" at 11,3 point pt 7 ps .65
set label "11" at 11.85,3 left
set arrow from -10,2 to 0,2 nohead dt 3 lw 1.2
set arrow from 0,2 to 16,2 nohead lw 1.2
set label "" at -10,2 point pt 6 ps .65
set label "10" at -10.85,2 right
set label "" at 16,2 point pt 7 ps .65
set label "16" at 16.85,2 left
set arrow from -6,1 to 0,1 nohead dt 3 lw 1.2
set arrow from 0,1 to 16,1 nohead lw 1.2
set label "" at -6,1 point pt 6 ps .65
set label "6" at -6.85,1 right
set label "" at 16,1 point pt 7 ps .65
set label "16" at 16.85,1 left
plot NaN notitle
