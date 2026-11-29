# Five-stage Freq-40 path. One row, open rail, no enclosures. All lengths in SVG canvas units.
set terminal svg size 538,82 font 'IBM Plex Sans,8' noenhanced
set monochrome
set output 'qwen36-typst-pipeline-20261129-r06.svg'
set margins at screen 0, at screen 1, at screen 0, at screen 1
set xrange [0:538]; set yrange [82:0]
unset key; unset tics; unset border
array place[5]=[2,108,216,324,435]
array role[5]=['01   SOURCE','02   CPU PROFILE','03   CPU PRUNE','04   GPU RECOVERY','05   HOLDOUT']
array title[5]=['Qwen3.6-35B-A3B','Count top-8 routes','Keep 40 per layer','Tune LoRA + routers','Grade 100 prompts']
array detail[5]=['Text tower · 40 layers','200 Typst-Train docs','7.46B parameters','500 BF16 steps','clean-v1 · typst compile']
array last[5]=['256 routed per layer','41,421 tokens','13.90 GiB BF16','RX 7900 XTX · 24 GB','pdftotext checks for text']
 do for [i=1:5] {
   x=place[i]; set label role[i] at x,7 left font 'IBM Plex Mono,7.1' front
   set label '' at x+2,23 point pt 7 ps .65 front
   if (i<5) {set arrow from x+5,23 to place[i+1]-4,23 head filled size screen .009,22,55 lw .8 lc rgb 'black'}
   set label title[i] at x,39 left font 'IBM Plex Sans Bold,10' front
   set label detail[i] at x,55 left font ',8' front
   set label last[i] at x,69 left font ',8' front
 }
plot NaN notitle
