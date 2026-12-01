# Full-width A4 figure. Counts are documents, not the number of elements inside them.
# Source: outcomes/holdout-audit-2026-12-01.md, sections 1 and 2.
set terminal svg size 548,169 font 'IBM Plex Sans,8' noenhanced
set monochrome
set output 'qwen36-typst-holdout-20261201.svg'
set margins at screen 0, at screen 1, at screen 0, at screen 1
set xrange [0:548]
set yrange [169:0]
unset border
unset key
unset tics

base = 136
ink = '#292929'
gray = '#636363'
guide = '#c4c4c4'
set arrow from 269,1 to 269,167 nohead lw .55 lc rgb guide back
set label 'A   PDF text vs. native tables' at 1,6 left font 'IBM Plex Sans Bold,10.3'
set label 'B   Text passes by reference length' at 278,6 left font 'IBM Plex Sans Bold,10.3'

# Panel A: counts on 32 table requests. Print a numeral even for a zero-height bar.
set object rect from 1,16 to 10,22 fc rgb '#d1d1d1' fs solid 1 border lc rgb gray lw .6
set label 'PDF with text' at 14,19 left
set object rect from 82,16 to 91,22 fc rgb ink fs solid 1 noborder
set label 'Native table' at 95,19 left
set label '32 requests' at 257,19 right font ',7.8'
array arm[6] = ['Intact','Freq','Div','Freq','Div','TIE']
array center[6] = [38,76,114,163,201,239]
array has_text[6] = [1,8,10,15,11,12]
array has_table[6] = [1,0,0,13,11,10]
left_y(v) = base - 6.42*v
do for [tick=0:15:5] {
    set arrow from 17,left_y(tick) to 258,left_y(tick) nohead lw .55 lc rgb (tick == 0 ? gray : guide) back
    set label sprintf('%d',tick) at 14,left_y(tick) right font ',7.5'
}
do for [i=1:6] {
    x = center[i]
    set object rect from x-11,left_y(has_text[i]) to x-1,base front fc rgb '#d1d1d1' fs solid 1 border lc rgb gray lw .6
    if (has_table[i] > 0) {
        set object rect from x+1,left_y(has_table[i]) to x+11,base front fc rgb ink fs solid 1 noborder
    }
    set label sprintf('%d',has_text[i]) at x-6,left_y(has_text[i])-5.9 center font ',7.6'
    set label sprintf('%d',has_table[i]) at x+6,left_y(has_table[i])-5.9 center font ',7.6'
    set label arm[i] at x,base+8 center
}
set arrow from 21,base+16 to 132,base+16 nohead lw .65 lc rgb gray
set arrow from 144,base+16 to 257,base+16 nohead lw .65 lc rgb gray
set label 'No recovery · CPU' at 76,base+25 center
set label 'Run B · GPU' at 201,base+25 center

# Panel B: independent recipe sequences; only Freq has a measured intermediate Run A.
set arrow from 279,19 to 296,19 nohead dt 2 lw 1.05 lc rgb gray back
set object rect from 285,17 to 289,21 front fc rgb 'white' fs solid 1 border lc rgb gray lw .85
set label 'Short (<512; n=46)' at 300,19 left
set arrow from 401,19 to 418,19 nohead lw 1.35 lc rgb ink
set object circle at 409,19 size 2.2 fc rgb ink fs solid 1 noborder
set label 'Long (≥512; n=54)' at 422,19 left
array stage[7] = ['384','A','B','384','B','384','B']
array pos[7] = [311,340,369,410,447,492,529]
array short_ref[7] = [18,19,19,20,18,19,19]
array long_ref[7] = [4,7,13,1,7,4,11]
right_y(v) = base - 4.93*v
do for [tick=0:20:5] {
    set arrow from 295,right_y(tick) to (tick == 0 ? 541 : 300),right_y(tick) nohead lw .55 lc rgb gray back
    set label sprintf('%d',tick) at 292,right_y(tick) right font ',7.5'
}
do for [i=1:7] {
    x = pos[i]
    if (i != 1 && i != 4 && i != 6) {
        set arrow from pos[i-1],right_y(short_ref[i-1]) to x,right_y(short_ref[i]) nohead dt 2 lw 1.05 lc rgb gray
        set arrow from pos[i-1],right_y(long_ref[i-1]) to x,right_y(long_ref[i]) nohead lw 1.35 lc rgb ink
    }
    set object rect from x-2.1,right_y(short_ref[i])-2.1 to x+2.1,right_y(short_ref[i])+2.1 front fc rgb 'white' fs solid 1 border lc rgb gray lw .85
    set object circle at x,right_y(long_ref[i]) size 2.3 front fc rgb ink fs solid 1 noborder
    set label sprintf('%d',short_ref[i]) at x,right_y(short_ref[i])-7.5 center front font ',7.6'
    set label sprintf('%d',long_ref[i]) at x,right_y(long_ref[i])-7.5 center front font ',7.6'
    set label stage[i] at x,base+8 center
}
set arrow from 299,base+16 to 381,base+16 nohead lw .65 lc rgb gray
set arrow from 397,base+16 to 459,base+16 nohead lw .65 lc rgb gray
set arrow from 479,base+16 to 541,base+16 nohead lw .65 lc rgb gray
set label 'Freq-40' at 340,base+25 center
set label 'Goodfire-Div-40' at 428.5,base+25 center
set label 'EXPERT-TIE' at 510.5,base+25 center
plot NaN notitle
