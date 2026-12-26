# *The Weight of Stillness* — Vagabond 60s Living Story Cinema Test

A 60-second vertical cinema short (`9:16`, `1080×1920`, `30 fps`, **`-14.2 LUFS` / `-1.6 dBTP`**) built with the `living-story-cinema-master` pipeline.

> **[▶ Watch / Download `vagabond_cinema_master.mp4` (54.9 MB) — Release `v1.0.0`](https://github.com/bassemsaeed/vagabond-cinema-test/releases/download/v1.0.0/vagabond_cinema_master.mp4)**  
> *(Or open the [Releases page](https://github.com/bassemsaeed/vagabond-cinema-test/releases/tag/v1.0.0).)*

---

## Climax Strike Verification (`00:48.30`)

| Impact Flash (`00:48.32`) | Behind-Character `斬` Slash (`00:48.52`) |
| :---: | :---: |
| ![Impact Frame](qa/impact_frame_check.jpg) | ![Climax Slash](qa/climax_slash_check.jpg) |

## 30-Frame Contact Sheet (1 frame every 2 s)

![30-Frame Contact Sheet](qa/contact_sheet.jpg)

## OpenCV Gutter Segmentation (Right-to-Left Manga Order)

| Sekigahara (4 panels) | Kyoto Duel (3 panels) |
| :---: | :---: |
| ![Sekigahara Layout](qa/layout_page_sekigahara.jpg) | ![Kyoto Duel Layout](qa/layout_page_kyoto_duel.jpg) |

---

## Studio Architecture & Specs
- **Palette Lock:** `ink_dark #11100E` · `paper_tone #E8E1D1` · `accent #B8201E`
- **2-Font Lock:** `ShipporiMincho` (`Regular` / `ExtraBold`) + `Inter`
- **Visual Mix:** `~58%` living manga panels (2 OpenCV-segmented Infinite Page flights + 4 `rembg`/harmonic-diffused 2.5D hero panels) · `~42%` procedural atmospheric rain cutaway, organic sumi-e ink bloom, volumetric 2D shadow theater, and animated western/central Japan journey map
- **Audio Master:** 5-layer mix (storyteller VO verified with `faster-whisper`, stereo rain/wind + isolated drips, Hirajoshi bowed drone + taiko heartbeat, Foley blade glint/unsheathe, frame-exact sub-bass slash + wooden clack), EBU R128 two-pass mastered to `-14.2 LUFS` / `-1.6 dBTP`

### Files
- [`story_bible.md`](story_bible.md) — Visual mix, palette, font lock, and audio world bible
- [`paper_edit.md`](paper_edit.md) — Second-by-second Director's Cut timeline and tension curve
- [`src/gen_vo.py`](src/gen_vo.py) — Beat-by-beat storyteller TTS generator
- [`src/cv_pipeline.py`](src/cv_pipeline.py) & [`src/cv_polish.py`](src/cv_polish.py) — OpenCV panel detection, `rembg` foreground slicing, and harmonic watercolor background diffusion
- [`src/build_audio.py`](src/build_audio.py) — 5-layer soundscape synthesis, loudnorm mastering, and `librosa` envelope extraction
- [`src/cinema_engine.html`](src/cinema_engine.html) — Deterministic `1080×1920` Canvas Cinema Engine
- [`src/render_frames.py`](src/render_frames.py) — Headless Playwright → FFmpeg H.264/AAC renderer & contact-sheet generator
