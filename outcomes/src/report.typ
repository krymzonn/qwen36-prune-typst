// Condensed Broadsheet Notes - Spec v0.5.3 (Classical Print Scale: 9.5 / 7.8 / 6.0 pt)
// 1-line serif swap: "Libertinus Serif", "IBM Plex Serif", "Source Serif 4"
#let body-serif   = "Libertinus Serif"
#let ui-sans      = "IBM Plex Sans"
#let code-mono    = ("GoMono Nerd Font Mono", "IBM Plex Mono")
#let doc-title    = "QWEN3.6-35B-A3B / EXECUTABLE TYPST"

// Print preset: "dcp7055" (Brother DCP-7055 + brlaser), "screen" (PDF/generic), "unfilled" (pure black)
#let print-preset = sys.inputs.at("preset", default: "screen")
#let tint-fill    = if print-preset == "dcp7055" { luma(195) } else if print-preset == "screen" { luma(236) } else { none }
#let zebra-fill   = if print-preset == "dcp7055" { luma(206) } else if print-preset == "screen" { luma(244) } else { none }

// Light brand chrome: "none" | "footer" (bottom-right collet) | "stamp" (footer + whitespace mark) | "header" (masthead seal)
#let brand-mode   = "footer"
#let brand-url    = "scalinghorizon.ch"

#set document(title: doc-title)

#let note(body) = text(font: ui-sans, stretch: 75%, size: 6.0pt, style: "italic", body)

// Procedural Scaling Horizon rectilinear H-monogram (14x14 grid; swap for image("sh-H.svg", height: size) if preferred)
#let sh-mark(size: 8.5pt, fill: black, baseline: 1.0pt) = {
  let u = size / 14
  box(width: size, height: size, baseline: baseline, {
    // Left outward-bracketed pillar + grounded plinth
    place(top + left, dx: 0pt, dy: 0pt, rect(width: 3.6 * u, height: 1.1 * u, fill: fill))
    place(top + left, dx: 1.8 * u, dy: 0pt, rect(width: 1.8 * u, height: 14 * u, fill: fill))
    place(top + left, dx: 0pt, dy: 12.4 * u, rect(width: 3.6 * u, height: 1.6 * u, fill: fill))
    // Right outward-bracketed pillar + grounded plinth
    place(top + left, dx: 10.4 * u, dy: 0pt, rect(width: 3.6 * u, height: 1.1 * u, fill: fill))
    place(top + left, dx: 10.4 * u, dy: 0pt, rect(width: 1.8 * u, height: 14 * u, fill: fill))
    place(top + left, dx: 10.4 * u, dy: 12.4 * u, rect(width: 3.6 * u, height: 1.6 * u, fill: fill))
    // Crossbar + central box-and-whisker core
    place(top + left, dx: 3.6 * u, dy: 6.5 * u, rect(width: 6.8 * u, height: 1.0 * u, fill: fill))
    place(top + left, dx: 5.0 * u, dy: 4.1 * u, rect(width: 4.0 * u, height: 5.8 * u, stroke: 1.0 * u + fill, fill: none))
    place(top + left, dx: 5.5 * u, dy: 1.5 * u, rect(width: 3.0 * u, height: 0.9 * u, fill: fill))
    place(top + left, dx: 6.55 * u, dy: 2.4 * u, rect(width: 0.9 * u, height: 1.2 * u, fill: fill))
    place(top + left, dx: 6.55 * u, dy: 10.4 * u, rect(width: 0.9 * u, height: 1.2 * u, fill: fill))
    place(top + left, dx: 5.5 * u, dy: 11.6 * u, rect(width: 3.0 * u, height: 0.9 * u, fill: fill))
  })
}

// Optional understated whitespace monogram (use in open column tail when brand-mode == "stamp")
#let brand-stamp(size: 14pt, fill: if tint-fill != none { tint-fill } else { black }) = align(right,
  block(above: 3pt, below: 0pt, sh-mark(size: size, fill: fill, baseline: 0pt)),
)

#set page(
  paper: "a4",
  margin: (x: 8.5mm, top: 8.5mm, bottom: if brand-mode in ("footer", "stamp") { 9.8mm } else { 8.5mm }),
  header-ascent: 28%,
  footer-descent: 14%,
  // The opener has no running header. Set its folio opposite the existing footer mark.
  foreground: context if counter(page).get().first() == 1 {
    place(bottom + left, dx: 8.5mm, dy: -6.4mm, note[Page #counter(page).display("1 / 1", both: true)])
  },
  header: context if counter(page).get().first() > 1 {
    align(right, note[#doc-title --- Page #counter(page).display("1 / 1", both: true)])
  },
  footer: if brand-mode in ("footer", "stamp") {
    align(right, grid(
      columns: (auto, auto), column-gutter: 4.5pt, align: horizon,
      text(font: code-mono, stretch: 100%, size: 6.8pt, fill: black, brand-url),
      sh-mark(size: 6.8pt, fill: black, baseline: 0pt),
    ))
  } else { none },
)

#set text(
  font: body-serif, stretch: 100%, size: 9.5pt,
  fill: black, hyphenate: true,
)

// Gestalt rhythm: within-line leading (0.45em) < list item gap (0.58em) < paragraph gap (0.72em)
#set par(leading: 0.45em, spacing: 0.72em, justify: false)

// Typst raw applies 0.8em internally: inline 94%, code blocks 96% of local type
#show raw: set text(font: code-mono, stretch: 100%)
#show raw.where(block: false): set text(size: 1.175em)
#show raw.where(block: true): set text(size: 1.2em)
#show math.equation.where(block: false): set text(size: 0.88em, stretch: 100%)

// Tight procedural vector markers (4.4 x 4.6 pt box; toner-safe 0.38 pt stroke & 0.85 pt dense gap)
#let mbox(body) = box(
  width: 4.4pt, height: 4.6pt, baseline: 0.25pt,
  align(center + horizon, body),
)

#let bars(n) = mbox(stack(
  dir: ttb,
  spacing: if n <= 2 { 1.15pt } else { 0.85pt },
  ..range(n).map(_ => line(length: 4.2pt, stroke: 0.38pt + black)),
))

#let m-dot  = mbox(circle(radius: 1.40pt, fill: black))
#let m-ring = mbox(circle(radius: 1.40pt, stroke: 0.48pt + black))
#let m-sq   = mbox(rect(width: 2.55pt, height: 2.55pt, fill: black))
#let depth-markers = (m-dot, m-ring, bars(1), bars(2), bars(3), bars(4))

// Single-pass 2-tier list system + supplementary subclass (zero state, 1 layout pass)
// Tight step per level: ~2.40 mm (lvl 1-2) / ~2.25 mm (lvl 3+) via compact mbox + body-indent
// Normal: lvl 1-2 = 9.5pt serif (0.45em lead / 0.58em item); lvl 3+ = 7.8pt sans (0.36em / 0.48em)
// #supp : lvl 1-2 = 7.25pt sans (0.35em lead / 0.48em item); lvl 3+ = 6.0pt sans (0.32em / 0.44em)
#set list(
  tight: true, indent: 0pt, body-indent: 0.85mm,
  spacing: 0.58em, marker: depth-markers,
)

#show list: it => context {
  let s = text.size
  if s > 9.495pt {
    set text(size: 9.49pt)
    it
  } else if s > 9.485pt {
    set text(size: 9.48pt)
    it
  } else if s > 9.0pt {
    set text(font: ui-sans, stretch: 75%, size: 7.80pt)
    set par(leading: 0.36em, spacing: 0.56em)
    set list(body-indent: 0.70mm, spacing: 0.48em)
    it
  } else if s > 7.245pt and s < 7.26pt {
    set text(size: 7.24pt)
    set list(body-indent: 0.75mm, spacing: 0.48em)
    it
  } else if s > 7.235pt and s < 7.26pt {
    set text(size: 7.23pt)
    set list(body-indent: 0.75mm, spacing: 0.48em)
    it
  } else if s > 7.20pt and s < 7.26pt {
    set text(size: 6.00pt)
    set par(leading: 0.32em, spacing: 0.50em)
    set list(body-indent: 0.65mm, spacing: 0.44em)
    it
  } else {
    it
  }
}

#let ex(body) = {
  set list(marker: m-sq)
  body
}

#let supp(body) = block(above: 2.6pt, below: 2.2pt, {
  set text(font: ui-sans, stretch: 75%, size: 7.25pt)
  set par(leading: 0.35em, spacing: 0.55em)
  body
})

// Tight figure container: eliminates 6.8pt paragraph padding around plots & captions
#let fig(img, caption: none) = block(
  width: 100%, above: 2.0pt, below: 2.5pt,
  if caption == none {
    img
  } else {
    stack(dir: ttb, spacing: 1.5pt, img, note(caption))
  },
)

#let masthead(title, meta) = block(
  width: 100%, stroke: (bottom: 0.95pt + black),
  inset: (bottom: 2.4pt), below: 10pt,
)[
  #let show-seal = brand-mode == "header"
  #let meta-line = if show-seal [#meta #h(3pt)|#h(3pt) #brand-url] else { meta }
  #grid(
    columns: if show-seal { (auto, 1fr, auto) } else { (1fr, auto) },
    column-gutter: if show-seal { 2.4mm } else { 4mm },
    align: if show-seal { (left + bottom, left + bottom, right + bottom) } else { (left + bottom, right + bottom) },
    ..(if show-seal { (sh-mark(size: 12.5pt, fill: black, baseline: 0.5pt),) } else { () }),
    text(font: ui-sans, stretch: 75%, size: 14.5pt, weight: "bold", tracking: 0.2pt, title),
    text(font: code-mono, stretch: 100%, size: 9.5pt, meta-line),
  )
]

// Bottom stroke hugs the title block, never the flush-right tag
#let sec(title, tag: none) = block(
  above: 6.0pt, below: 3.0pt, sticky: true, width: 100%,
  {
    set par(leading: 0.55em)
    let heading = block(
      inset: (bottom: 1.6pt), stroke: (bottom: 0.6pt + black),
      text(font: ui-sans, stretch: 75%, size: 11.0pt, weight: "bold", tracking: 0.15pt, title),
    )
    if tag == none {
      heading
    } else {
      grid(
        columns: (1fr, auto), column-gutter: 2mm,
        align: (left + bottom, right + bottom),
        heading,
        pad(bottom: 1.6pt, text(font: code-mono, stretch: 100%, size: 10pt, tag)),
      )
    }
  },
)

#let runin(lead, body) = [*#lead.---* #body]

// Tint block at 7.60pt (safely outside #supp's 7.20-7.26pt window)
// In "unfilled" preset, switches automatically to a 1.4pt pure-black left accent bar
#let tint(body) = block(
  width: 100%,
  fill: tint-fill,
  stroke: if tint-fill == none { (left: 1.4pt + black) } else { none },
  inset: if tint-fill == none { (left: 4.5pt, right: 1.5pt, y: 2.0pt) } else { (x: 4.2pt, y: 3.4pt) },
  above: 4.2pt, below: 3.2pt,
  {
    set text(font: ui-sans, stretch: 75%, size: 7.60pt)
    set par(leading: 0.40em, spacing: 0.60em)
    set list(body-indent: 0.75mm, spacing: 0.48em)
    body
  },
)

// Adaptive open L-frame table:
// - zebra: auto enables alternating rows when data-cells > 9 and data-rows >= 4
//   (uses calibrated zebra-fill, or 0.18pt dashed black row rules in "unfilled" preset)
// - size: auto steps 7.8pt -> 8.6pt when space allows without wrap bloat; explicit size is natively breakable
#let ltable(columns: auto, vcol: 1, zebra: auto, size: auto, ..args) = {
  let ncols = if type(columns) == array { columns.len() } else if type(columns) == int { columns } else { 1 }
  // Legacy fr tracks must not stretch short tables to the slot edge
  let tracks = if type(columns) == array {
    columns.enumerate().map(((i, c)) => if i == ncols - 1 or type(c) == fraction { auto } else { c })
  } else { columns }
  let data-cells = calc.max(0, args.pos().len() - ncols)
  let use-zebra = if zebra == auto { ncols > 0 and data-cells > 9 and data-cells >= 4 * ncols } else { zebra }
  let build(sz) = {
    set text(font: ui-sans, stretch: 75%, size: sz, number-width: "tabular")
    set par(leading: 0.34em, spacing: 0.48em)
    show table.cell.where(y: 0): set text(weight: "bold")
    table(
      columns: tracks,
      inset: (x, _) => (left: 3.2pt, right: if x == ncols - 1 { 0pt } else { 3.2pt },
        y: if sz > 8pt { 2.85pt } else { 2.55pt }),
      align: left + top,
      fill: (_, y) => if use-zebra and zebra-fill != none and y > 0 and calc.rem(y, 2) == 0 { zebra-fill } else { none },
      stroke: (x, y) => (
        top: none, right: none,
        bottom: if y == 0 { 0.3pt + black } else if use-zebra and zebra-fill == none and y > 0 { (paint: black, thickness: 0.18pt, dash: (0.6pt, 1.6pt)) } else { none },
        left: if x == vcol { 0.2pt + black } else { none },
      ),
      ..args
    )
  }
  if size != auto {
    build(size)
  } else {
    layout(avail => {
      let t-sm = build(7.8pt)
      let t-lg = build(8.6pt)
      let m-sm = measure(width: avail.width, t-sm)
      let m-lg = measure(width: avail.width, t-lg)
      if m-lg.width <= avail.width + 0.5pt and m-lg.height <= avail.height and m-lg.height <= m-sm.height * 1.22 {
        t-lg
      } else {
        t-sm
      }
    })
  }
}

// Context-sensitive 2-column band with ultra-thin 0.2pt vertical hairline
#let twocol(split: (57%, 43%), left-body, right-body) = grid(
  columns: split,
  inset: (x, _) => if x == 0 { (right: 2.6mm) } else { (left: 2.6mm) },
  stroke: (x, _) => (
    top: none, bottom: none, right: none,
    left: if x == 1 { 0.2pt + black } else { none },
  ),
  left-body, right-body,
)

// Symmetric 3-column comparison band with ultra-thin 0.2pt hairlines (zero outer box)
#let threecol(a, b, c) = grid(
  columns: (1fr, 1fr, 1fr),
  inset: (x, _) => if x == 0 { (right: 2.2mm) } else if x == 1 { (x: 2.2mm) } else { (left: 2.2mm) },
  stroke: (x, _) => (
    top: none, bottom: none, right: none,
    left: if x > 0 { 0.2pt + black } else { none },
  ),
  a, b, c,
)

#let symglyph(body) = text(font: "DejaVu Sans", stretch: 100%, size: 0.93em, body)

#masthead(doc-title, [RESEARCH NOTE | 29 NOV 2026])
#runin[Training targets mattered more than expert choice][84.4% of routed expert slots pruned; BF16 recovery on one 24 GB GPU. Longer examples, then bare Typst: 22 → 26 → 32 PDFs with text per 100 prompts; expert variants: 21–23. At 1,024 tokens, bare targets raised reference loss from 0.855 to 0.941 but yielded six more text renders.]

#twocol(split: (49%, 51%))[
#sec()[Five recoveries, one holdout]
- Same 767 training rows, 500 optimizer steps; same 100 held-out document requests
- Training window: prompt plus target; generation cap: 1,024 new tokens throughout
- All three short-window arms train on original targets; A and B start independently from Freq-40

#ltable(columns: 5,
  [Training window · target], [Compile], [PDF text], [At cap], [Ref. NLL],
  [Freq-40 · 384 original], [24], [22], [53], [0.960],
  [Goodfire-Div-40 · 384], [23], [21], [46], [0.954],
  [EXPERT-TIE · 384], [25], [23], [44], [0.961],
  [A · Freq-40 · 1,024 original], [28], [26], [48], [0.855],
  [B · Freq-40 · 1,024 bare], [34], [32], [42], [0.941],
)

#sec()[Which prompts changed?]
#fig(image("qwen36-typst-paired-20261129-r06.svg", width: 100%), caption: [Same 100 prompt keys; losses left, gains right. Each comparison against the first named arm.])
- B vs baseline: 16 newly successful, 6 lost; net +10
  - Both rendered text on 16; neither on 62
  - First 50 prompts: 13 each; last 50: baseline 9, B 19
- Three 384-token arms: 15 common successes, 30 in their union
  - No single arm reached 30
  - B covered 17 of those 30 and 15 others

#sec()[What did a capped response look like?]
*Observed endings in Freq-40 baseline outputs*
#ltable(columns: 2,
  [Freq-40 example], [Output at cutoff],
  [Layout tips], [Midway through a new tip],
  [Differentiation], [Same derivative scaffold again],
  [Equation], [Uninterrupted run of zeros],
)
- Repeat flag checks final 800 characters. Unflagged #symglyph[≠] coherent
- Cap hit #symglyph[≠] compile failure: four of B’s 42 capped outputs yielded text

#sec()[What can 100 prompts establish?]
- One seed, one validation set; early slices informed the ablations
- No measurement of general capability retention against the intact model
#tint[Extractable text verifies neither page layout nor fulfillment of the document request]

][
#sec()[Why change window and format?]
- First 50 prompts, before → after 384-token recovery
  - Reference loss fell from about 1.5 to 0.96
  - Text renders: Freq-40 13 → 13; Div-40 13 → 13; TIE 15 → 12
- The prompt requested bare source; 753/767 targets still had prose outside a Typst fence

#ltable(columns: 3,
  [Window · target], [Complete with EOS], [Supervised tokens/pass],
  [384 original], [214/767 (27.9%)], [178,973],
  [1,024 original], [442/767 (57.6%)], [441,288],
  [1,024 bare], [471/767 (61.4%)], [400,470],
)

- A: more document content and endings; not an end-of-sequence (EOS) effect alone
- B: strip the outer wrapper; preserve code examples inside the document
  - No rows dropped
  - Before truncation: 741/767 bare references compile; 727 yield text

#sec(tag: "clean-v1")[What counts as executable?]
- Prompt-disjoint split, image-file filter, greedy decoding with thinking disabled
- Grade raw response and extracted source separately
  - Extract one complete Typst fence when available
    - No invented closing fence
    - No unique extraction: grade unchanged response
  - Compile within 10 s; require non-whitespace PDF text for the text metric
- Raw text counts reverse the ranking: TIE 48 vs B 32; extracted: 23 vs 32
  - A Markdown fence can typeset literal code
  - All 100 B grades unchanged by extraction
- Reference loss: mean negative log-likelihood (NLL) on original completions, including for B
  - Mask prompts; score at most 512 tokens per completion
  - Aggregate by token count, not slice size: 43,535 tokens per arm
#tint[- No text need not mean a blank page
  #ex[- B’s red 100 pt #symglyph[×] 50 pt rectangle and full-width line: both compile, neither yields text]]

#sec()[A reward for the document, not its wrapper]
- White Circle Halo proposal: GRPO for one-page technical reference sheets
  - Even B failed to compile on 66/100; lower reference loss favored A
  - Compare several completions per prompt on three checks
    - Source compiles; reject literal code dumps
    - Rendered layout fits one page and stays legible
    - Requested content present, including non-text marks
#tint[Proposed checks, not validated rewards. No RL result reported]

]
#sec[More text renders, fewer unclassified capped failures]
#fig(image("qwen36-typst-stack-20261129-r06.svg", width: 100%, alt: "Five 100-prompt stacks, in legend order: Freq-40 22/9/43/24/2; Div-40 21/7/39/31/2; TIE 23/6/37/32/2; A 26/13/32/27/2; B 32/10/28/28/2."), caption: [Freq-40 → A → B: PDFs with text 22 → 26 → 32; unclassified capped failures 43 → 32 → 28. One exclusive outcome per prompt; capped text renders count in the first segment.])
#note[Evidence: README.md; results/five-arm-wrap.json, context-preflight.json, bare-target-compile-audit.json and per-prompt clean-v1 grades. Holdout outputs paired by prompt key.]
#pagebreak()
#twocol(split: (50%, 50%))[
#sec()[From 256 experts to 40]
- Text tower only; 40 layers, one shared expert per layer
- CPU calibration: 200 Typst-Train documents, 41,421 tokens
  - Count top-8 assignments within each layer
  - Keep 40 most-selected experts and corresponding router rows
    - 1,600/10,240 routed slots retained
    - Top-8 compute pattern and shared expert preserved
- Freq-40: 7.46B parameters; 13.90 GiB of BF16 weights

#sec()[Frequency plus descriptor-guided diversity]
- Goodfire-Div-40: layer-normalized log1p(count) plus expert descriptor keywords
  - Utility = 0.70 #symglyph[×] frequency + 0.30 #symglyph[×] semantics
  - Greedy MMR: 0.75 #symglyph[×] utility #symglyph[−] 0.25 #symglyph[×] maximum router-key cosine to selected rows
- 374/1,600 slots replaced (23.4%); parameter count unchanged
- 10,240 descriptors from a rescored expert survey; neuron study supplies interpretability context
- Router-key similarity #symglyph[≠] expert-output similarity; selector bundles two changes

#sec()[What fit on one card?]
- Threadripper 7960X / 128 GB for surgery; RX 7900 XTX / 24 GB for recovery
- BF16, SDPA, eager experts, activation checkpointing
  - LoRA rank 8, alpha 16: attention and shared-expert projections
  - Train routers; freeze routed experts
  - Microbatch 1, accumulation 4; learning rate 1e#symglyph[−]4; seed 42

#ltable(columns: 3,
  [Arm], [Train min], [Peak allocated GiB],
  [#box[Freq-40]], [70.0], [14.32],
  [Div-40], [68.9], [14.32],
  [TIE], [107.6], [14.70],
  [A], [80.2], [14.74],
  [B], [78.2], [14.74],
)

#tint[Allocated GPU memory #symglyph[≠] total VRAM in use; equal steps #symglyph[≠] equal cost]

#sec()[Recompute or rerun]
- From saved outputs, no weights: `python3 scripts/07_audit_recovery.py --wrap`
- To retrain B, keep original prompt eligibility: `--max-length 1024 --cohort-limit 384 --target-format bare`
- `results/context-preflight.json`: ordered cohort hash, EOS count and token totals
- `scripts/context_ladder.py`: match 25 + 25 + 50 prompts and reference-token denominators

][
#sec()[Sharing storage, widening the router]
- EXPERT-TIE starts with the exact Freq-40 experts
- Layers 4–35: eight four-layer groups; first and last four layers unchanged
  - Concatenate four banks of 40: 160 experts per pool, no weight averaging
  - Attention, norms and routers stay layer-specific
    - Initialize each router from all four sets of keys
    - Native bias 0; penalize sibling slots
- No extra expert weights; expanded routers add 7.87M parameters (about 15 MiB BF16)
- Trainable parameters: 11,386,880 for Freq-40 vs 19,256,320 for TIE
#fig(image("qwen36-typst-bias-20261129-r06.svg", width: 100%), caption: [CPU sibling-bias sweep. Dotted target: 90–98% native routes; absolute reference-loss change ≤0.05.])
- Five validation prompts informed the warm start
  - At #symglyph[−]2.0: native share in range, loss increase too large
  - At #symglyph[−]3.0: too few sibling routes
  - Selected #symglyph[−]2.5: 97.39% native, reference loss +0.0212 vs Freq-40

#sec()[Who borrows from whom?]
- GPU: same 25 teacher-forced prompts and references before and after recovery
  - Sibling share of top-8 assignments: 2.62% → 2.80%
  - Block 2 moved the other way: 4.54% → 3.37%
- CPU replay: individual donor assignments, summed across borrowing layers
  - Map pooled positions back to original layer and expert ID
  - Rank donors by absolute change, not by total assignments

#ltable(columns: 4,
  [#h(2.5pt, weak: false)Donor], [Descriptor], [Before], [After],
  [#h(2.5pt, weak: false)L11/E229], [UI, layout and graphics], [2,207], [365],
  [#h(2.5pt, weak: false)L15/E133], [Code, document formatting], [1,741], [638],
  [#h(2.5pt, weak: false)L27/E200], [Math notation and STEM], [175], [1,028],
  [#h(2.5pt, weak: false)L23/E19], [Math and LaTeX notation], [794], [107],
  [#h(2.5pt, weak: false)L13/E58], [Code syntax skeleton], [0], [639],
)

#tint[Teacher-forced routes, not free generation; donor counts cannot explain which documents compiled]

]
#sec()[What transfers from earlier work?]
#ltable(columns: 3,
  [Source], [Transfer], [Limit here],
  [#link("https://aclanthology.org/2024.acl-long.334/")[Lu et al. · ACL 2024]], [Domain-specific calibration], [Reconstruction error in Mixtral; Freq-40 uses counts],
  [#link("https://arxiv.org/abs/2606.16825")[Jaggi · arXiv:2606.16825]], [Wider expert pools across depth], [Pretraining vs post-hoc pooling of frozen experts],
  [#link("https://www.goodfire.com/research/neurons-as-an-interpretable-basis")[Goodfire · Neurons (2026)]], [Interpretability via activations], [Per-token neuron masks, not a static expert ranking],
  [#link("https://doi.org/10.1145/290941.291025")[Carbonell & Goldstein · SIGIR 1998]], [Greedy relevance versus redundancy], [Router-key cosine is a proxy, not an output comparison],
  [#link("https://arxiv.org/abs/2402.03300")[Shao et al. · arXiv:2402.03300]], [Within-prompt reward comparisons], [Math RL results do not establish a Typst reward],
)

#sec[From checkpoint to executable document]
#fig(image("qwen36-typst-pipeline-20261129-r06.svg", width: 100%, alt: "Freq-40 path: Qwen text tower, CPU calibration, pruning from 256 to 40 routed experts per layer, single-GPU recovery, compilation and PDF text grading on 100 prompts."), caption: [Freq-40 path. Runs A and B each begin recovery from the checkpoint at stage 03; neither starts from the other’s adapter.])
#note[Repository: scripts/ for selection, training and grading; results/ for manifests, GPU counts and CPU replay; results/goodfire_div40_selection.json for selected expert IDs and descriptor checksum.]
#pagebreak()

#sec(tag: "ADDENDUM · 1 DEC 2026")[#text(size: 14.5pt)[Holdout Audit & Intact Baseline]]
#block(above: 10pt, below: 11pt, grid(
  columns: (119mm, 1fr), column-gutter: 5.5mm, align: (left + top, right + horizon),
  [
    #set par(justify: true)
    A PDF can pass the text check even when the requested table is missing. On the 32 table requests whose compiled reference contained one, neither pruned CPU baseline built a native Typst table. In Run B, Freq-40 did so on 13 of those requests, Goodfire-Div-40 on 11 and EXPERT-TIE on 10.

    Across all 100 prompts, these runs earned 32, 25 and 30 text passes, respectively. Most of their net gains over 384-token training came on longer references. The intact model had the lowest reference loss but only two text passes.

    Each run used the same batches of 25, 25 and 50 prompts, with greedy BF16 decoding and thinking turned off. Of the 100 reference documents, 97 compiled and 95 yielded non-whitespace PDF text.
  ],
  fig(image("qwen36-typst-loss-text-20261201.svg", width: 100%,
    alt: "One point per row of the table below: token-weighted reference NLL versus PDF text passes out of 100. The intact CPU model has the lowest loss (0.750) and two passes; Freq-40 B has the most passes (32) at 0.941. Open circles are CPU baselines; filled circles are GPU recoveries.")),
))

#sec(tag: "1,000 + 150 GPU controls regraded")[Ten configurations on the same 100 prompts]
#ltable(columns: (39%, 13%, 11%, 11%, 13%, auto),
  [Model / recipe], [Compiled / 100], [Text / 100], [Cap / 100], [Ref NLL ↓], [Native table / 32],
  [Intact 35B · CPU], [4], [2], [55], [*0.750*], [1],
  [Freq-40 · unrecovered CPU], [*43*], [21], [23], [1.482], [0],
  [Goodfire-Div-40 · unrecovered CPU], [30], [26], [38], [1.505], [0],
  [Freq-40 · 384 original], [24], [22], [53], [0.960], [11],
  [Goodfire-Div-40 · 384 original], [23], [21], [46], [0.954], [10],
  [EXPERT-TIE · 384 original], [25], [23], [44], [0.961], [8],
  [A · Freq-40 · 1,024 original], [28], [26], [48], [0.855], [9],
  [*B · Freq-40* · 1,024 bare], [34], [*32*], [42], [0.941], [*13*],
  [*B · Goodfire-Div-40* · 1,024 bare], [27], [25], [41], [0.946], [11],
  [*B · EXPERT-TIE* · 1,024 bare], [32], [30], [43], [0.938], [10],
)
#note[Of Freq CPU’s 43 compiles, 10 were empty and 12 contained only thinking tags. Intact: 41/45 uncapped answers failed. Seven recoveries on GPU; 1,024-new-token cap; NLL over 43,535 reference tokens.]

#sec[What the text score conceals]
#fig(image("qwen36-typst-holdout-20261201.svg", width: 100%, alt: "A: text versus native-table passes out of 32. Intact CPU 1/1; unrecovered Freq 8/0, Div 10/0; Run B Freq 15/13, Div 11/11, TIE 12/10. B: short versus long reference groups. Freq text passes across 384, A, B: short 18,19,19; long 4,7,13. Div 384 to B: short 20 to 18, long 1 to 7. TIE: short 19 to 19, long 4 to 11."),
  caption: grid(columns: (1fr, 1fr), column-gutter: 4mm,
    [A: 32 prompts mentioned tables and had one in the compiled reference. None supplied a `#table(...)` call. Intact wrote one on 18 prompts; only one document passed `query(table).len() > 0`.],
    [B: split by the full bare reference in tokens. Freq’s short-reference passes went 18→19→19; long-reference passes went 4→7→13. All six net gains from original targets (A) to bare Typst (B) came in the long group.]),
)
#tint[*Same GPU, before recovery → Run B.* Freq / Goodfire / TIE: text per 50 prompts, 13→13 / 13→15 / 15→15; native tables per 13 table requests, 0→4 / 0→5 / 0→5.]

#twocol(split: (50%, 50%))[
#sec[Did the requested element render?]
- *\#41 · Three-column table.* Intact and all recovered models built a table. Both unrecovered CPU models printed Markdown pipes. All ten received the same text point.

#block(above: 6pt, below: 6pt)[#grid(columns: (1fr, 1fr), column-gutter: 3mm,
  [#supp[*Freq CPU · printed PDF excerpt*]
   | Name | Age | City | |——|—|——| | Alice | 18 | London | …],
  [#supp[*Freq B · native table, re-set*]
   #ltable(columns: 3, vcol: none, zebra: false, size: 7.8pt,
     [Name], [Age], [City], [Alice], [25], [London], [Bob], [30], [Paris])],
)]

- *\#53 · Temperature conversion.* Freq B’s native conversion table passed the structure check. Its PDF reads *K = (C + 42.0) #symglyph[×] 1.67*.
  #ex[- At 0 °C, that rule gives 70.14 K. The correct value is 273.15 K.]
- *\#25 and \#47 · Drawings.* The red rectangle and full-width line were the only exact reference matches for intact and each of seven recoveries, ignoring whitespace. Both scored zero for text.
- *\#23 · Budget table.* Freq B and TIE B earned a text point by repeating “Dr.” hundreds of times. Neither built the budget table.
#tint[*Proposed Halo verifier:* (1) Does it compile? (2) Did the requested table or graphic render? (3) Are the specified values and formulas correct?]
][
#sec[Can reference loss pick the winner?]
#ltable(columns: (68%, auto),
  [Run B selection rule], [PDF text / 100],
  [Lowest reference NLL per prompt], [*29*],
  [Always use Freq-40], [*32*],
  [Any of the three arms passed], [*47*],
)
- The lowest-loss choice needs the gold answer. Its 29 passes equal the expectation from choosing uniformly. The union of 47 needs the grader’s verdict.
- *Paired text wins–losses.* Freq vs. TIE: 14–12 ($p = 0.845$); vs. Goodfire: 15–8 ($p = 0.210$).
  - Exact two-sided tests on disagreements. One seed and one holdout do not establish an architecture ranking.
- *Reference overlap.* Prompts were disjoint from training. Two answers shared training prefixes; all ten runs failed both.
  - \#60: same 1,665-token Gantt source; 922 tokens presented
  - \#69: 560-token shared prefix
- *Sensitivity.* Exclude those two, three broken references (\#18, \#42, \#90) and five TIE-bias prompts. On the remaining 90, Freq / Goodfire / TIE earned *30 / 22 / 28* text passes.
]

#sec[Systems, routing & replay]
#supp[*CPU generation:* intact / Freq / Goodfire: 7.84 / 7.81 / 7.83 tok/s. On nine prompts where all generated 1,024 tokens: medians of 129.6 / 129.5 / 130.1 s. \
*CPU vs. GPU:* loss ranks $rho approx 0.999$; 38/50 greedy answers differed per pruned model. *TIE, 384 → B:* teacher-forced sibling routes 2.800% → 2.685%; text passes 23 → 30. \
*Full audit:* #link("https://github.com/krymzonn/qwen36-prune-typst/blob/master/outcomes/holdout-audit-2026-12-01.md")[#underline[outcomes/holdout-audit-2026-12-01.md]]. Ten full runs of 100, plus three unrecovered GPU controls of 50. \
*Replay without weights:* `python3 scripts/09_audit_holdout.py --tokenizer /models/qwen3.6`]
