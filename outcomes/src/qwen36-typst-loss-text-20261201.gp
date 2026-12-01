# Page 3 opener. Run from outcomes/src; one point per row of the public audit ledger.
set terminal svg size 194,105 font 'IBM Plex Sans,7.4' noenhanced
set monochrome
set output 'qwen36-typst-loss-text-20261201.svg'

set datafile separator '|'
ledger = "< sed -n '/^| Model .*Native table/,/^$/ { s/[*]//g; p; }' ../holdout-audit-2026-12-01.md"
# A Markdown row starts with a pipe: field 2 is the recipe, 4 is PDF text, 6 is NLL.
backend_loss(device) = strstrt(strcol(2), device) ? column(6) : 1/0

set xrange [0.70:1.55]
set yrange [0:35]
set margins at screen 0.088, at screen 0.981, at screen 0.196, at screen 0.893
set border 3 lw 0.65 lc rgb '#606060'
set tics out nomirror scale 0.5 font ',6.8' textcolor rgb '#333333'
set xtics 0.75,0.25,1.5 format '%.2f' offset 0,0.62
set ytics 0,10,30 offset 0.35,0
unset key

set style line 1 pt 6 ps 0.68 lw 1.2 lc rgb '#242424'
set style line 2 pt 7 ps 0.31 lc rgb '#171717'
set label 'PDFs with text / 100' at screen 0.003,0.955 left font 'IBM Plex Sans Bold,8.1'
set label '' at screen 0.452,0.955 point ls 1
set label 'CPU baseline' at screen 0.479,0.955 left font ',7.15'
set label '' at screen 0.732,0.955 point ls 2
set label 'GPU recovery' at screen 0.756,0.955 left font ',7.15'
set label 'Reference loss (NLL; lower is better)' at screen 0.53,0.045 center

set label 'Intact' at 0.775,3.1 left
set label 'Run A' at 0.830,26 right
set arrow from 0.963,32 to 0.976,32 nohead lw 0.65 lc rgb '#727272'
set arrow from 0.976,32 to 0.976,25 nohead lw 0.65 lc rgb '#727272'
set arrow from 0.976,25 to 0.963,25 nohead lw 0.65 lc rgb '#727272'
set label 'Run B' at 0.992,28.5 left
set label '384-token' at 0.992,21.5 left
set label 'Unrecovered' at 1.453,23.5 right

plot ledger using (backend_loss(', CPU')):4 with points ls 1 notitle, \
     ledger using (backend_loss(', GPU')):4 with points ls 2 notitle
