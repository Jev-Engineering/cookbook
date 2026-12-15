# Asset Provenance

## assets/icon.png
- Date: 2026-12-15
- Tool and model: Codex CLI 0.177.4 / not exposed
- Seed: not supported
- Reference images: none
- Prompt:
```text
NEON NIGHT REPO ICON · Jev-Engineering/cookbook

Create one square 1024 × 1024 px image of a single repository glyph.
Use a crisp, flat geometric technical silhouette inspired by TypeSafe AI's precision typed-decision engineering, with clean high-contrast vector strokes and one distinct solid accent spark.
Keep the background one perfectly flat, untextured #1E1E1E dark charcoal fill with zero vignette, texture, gradient, drop shadow, bloom, or edge glow, and keep the entire glyph comfortably inside the central 688 × 688 px square.
Size class TALL: spans close to the full 688 px height and is about 400 to 600 px wide.

GLYPH: Tabbed Recipe Folio. A crisp vertical binder silhouette with three stepped geometric index tabs along the right margin and three minimal horizontal rule bars inside the cover.
SPARK PLACEMENT: One solid filled circular spark nested inside the middle index tab on the right edge.
PALETTE: crisp bold uniform-width geometric outline strictly in TypeSafe Rose Pink #F386A1 (no muddy glow halos); one solid filled accent spark strictly in Crisp TypeSafe White #FEFEFE.
The spark is the only filled shape and the only element in #FEFEFE; keep all outline strokes strictly in #F386A1 so the glyph and spark remain razor-sharp at 20 px and 48 px sizes. Zero cyan, zero teal, zero blue.

No text, letters, numbers, words, logos, brand marks, TypeSafe AI double-cube mark, human figures, or third-party IP.

Produce one image.
Do not render the repository name or any lettering in the image.

Fill the entire background with one perfectly flat #1E1E1E colour: no vignette, texture, gradient, shadow or glow in the background.
```
- Images requested: 1 per invocation (4 candidate slots); selected: slot 1 (reason: first passing candidate in generation order; passed strict family-ink, >= 4.5:1 contrast, live-area, and OCR checks with crisp 48 px legibility)
- Post-processing: showcase.py 1.0.0 (`content icon normalize --ground auto --strict --min-contrast 4.5` + `content icon check --strict --min-contrast 4.5 --ocr`); output sha256 `2a104e6142a1dce95b5682422ce2781ede161c63bcd01146d1e4cc6437802d66`; size 126.6 KB

Codex session `01a2794f-7e3b-76e1-9d0c-b3599df96f98`; raw candidate `$CODEX_HOME/generated_images/01a2794f-7e3b-76e1-9d0c-b3599df96f98/exec-f95cc29b-6a23-48d6-b556-3db2439d5128.png` (copied to scratch before normalization).
