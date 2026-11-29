# Target width in points (1 mm = 2.835 pt):
#   Sub-split (56-60 x 35 mm): 160,100   | Full right col (83 x 32 mm): 235,92
#   Full left col (100 x 35 mm): 285,98  | Full A4 span (190 x 45 mm): 538,128
set terminal svg size 285,92 font "IBM Plex Sans,7.0" enhanced
set monochrome
set output "qwen36-typst-bias-20261129-r06.svg"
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
set margins 5.5,1.8,3.1,1.8
set xrange [77:101.5]
set yrange [0:0.24]
set xtics (80,85,90,95,100)
set ytics ("0" 0,".05" .05,".10" .10,".15" .15,".20" .20)
set xlabel "Assignments to native experts (%)" offset 0,.85
set label "Excess reference loss" at graph 0,1.14
set arrow from 90,0 to 90,.05 nohead dt 3
set arrow from 90,.05 to 98,.05 nohead dt 3
set arrow from 98,.05 to 98,0 nohead dt 3
set label "target" at 92.7,.022 center font ",6.3"
set label "−1.5" at 80.4,.209 left
set label "−2.0" at 91.2,.098 right
set label "−3.0" at 99.8,.047 center
set label "−2.5" at 96.04,.124 center
set arrow from 96.19,.110 to 97.37,.032 nohead lw .5
plot "-" using 1:2 with points pt 6 ps .65 notitle, "-" using 1:2 with points pt 7 ps .8 notitle
91.77123944119559 0.07631488275858334
99.33550601039636 0.016010389812548986
79.52124959389214 0.21132058866029535
e
97.39494497238466 0.021239547861641173
e
