# 538 × 114 full-width strip. Position in canvas units; chart area 450 units = 100 prompts.
set terminal svg size 538,114 font 'IBM Plex Sans,8' noenhanced
set monochrome
set output 'qwen36-typst-stack-20261129-r06.svg'
set margins at screen 0, at screen 1, at screen 0, at screen 1
set xrange [0:538]; set yrange [114:0]
unset border; unset key; unset tics
# Source: results/five-arm-wrap.json, models.*.counts. Counts exclusive by grader priority.
array arm[5] = ['Freq-40','Goodfire-Div-40','EXPERT-TIE','A · 1,024 original','B · 1,024 bare']
array counts[25] = [22,9,43,24,2, 21,7,39,31,2, 23,6,37,32,2, 26,13,32,27,2, 32,10,28,28,2]
array keyname[5] = ['Nonempty render','Capped repeat','Capped unclassified','Uncapped error','No text']
array keyx[5] = [1,113,212,339,448]
array color[5] = ['#393939','#000000','#cbcbcb','#ffffff','#9c9c9c']
# Legend and five bars; a light separator between short- and long-window groups.
set arrow from 1,67.5 to 535,67.5 nohead dt 3 lw .35 lc rgb '#aaaaaa' back
leftx = 85.0; unit = 4.5
# White knockout only behind numbers on the striped segment.
# Explicit white vector rectangles: fixed clearance in both SVG and compiled PDF.
 do for [k=1:5] {
   x = keyx[k]
   if (k==2) {set object rect from x,2 to x+12,9 behind fc rgb '#000000' fs pattern 4 border lc rgb '#474747' lw .45} else {set object rect from x,2 to x+12,9 behind fc rgb color[k] fs solid 1 border lc rgb '#474747' lw .45}
   set label keyname[k] at x+16,5.5 left font ',8' front
 }
 do for [i=1:5] {
   y = 23+(i-1)*17 + (i>3?4:0)
   x = leftx
   set label arm[i] at leftx-6,y right font ',8.1' front
   do for [k=1:5] {
     v=counts[(i-1)*5+k]; w=v*unit
     if (k==2) {set object rect from x,y-6 to x+w,y+6 behind fc rgb '#000000' fs pattern 4 border lc rgb '#474747' lw .4} else {set object rect from x,y-6 to x+w,y+6 behind fc rgb color[k] fs solid 1 border lc rgb '#474747' lw .4}
     if (k==2) {
       halfwidth=(v<10 ? 4.1 : 6.4)
       set object rect from x+w/2-halfwidth,y-4.6 to x+w/2+halfwidth,y+4.6 back fc rgb '#ffffff' fs solid 1 noborder
       set label sprintf('%d',v) at x+w/2,y center front tc rgb '#000000' font ',8'
     } else {set label sprintf('%d',v) at x+w/2,y center front tc rgb (k==1?'#ffffff':'#000000') font ',8'}
     x=x+w
   }
   if (abs(x-(leftx+100*unit))>.001) {print 'ERROR: arm total differs from 100'; exit error}
 }
plot NaN notitle
