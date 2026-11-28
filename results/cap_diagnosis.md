# Freq-40 after 500 steps: five capped outputs
Inspected capped examples 1, 7, 13, 19 and 26 in slice order (offset 0 followed by 25).
- Offset 0, sample 3: proceeds into another differentiation example but repeats the same derivative scaffold.
- Offset 0, sample 13: enters a worked example; the equations drift and repeat terms before the cutoff.
- Offset 25, sample 1: advances through a layout about the GIL and stops midway through a new tip.
- Offset 25, sample 11: keeps adding italic styling examples (tables, lists, quotes, callouts); verbose but progressing.
- Offset 25, sample 25: ends in a long uninterrupted run of zeros inside an equation; clear degeneration.
The five show a mixture of document expansion, formula repetition and one obvious token loop.
Length does not imply correctness; a larger cap would not repair the degenerate number.
Keep greedy decoding and the 1,024-token cap fixed for the matched ablations.
