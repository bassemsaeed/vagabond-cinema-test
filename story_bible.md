# Story World Bible — *The Weight of Stillness* (Vagabond 60s Cinema Test)

## 1. Narrative Mode & Visual Mix Architecture
- **Mode:** MODE 1 — Manga Story Cinema (Takehiko Inoue *Vagabond* visual ethos)
- **Format:** `9:16` Vertical Cinema Short (`1080×1920`, `30 fps`, `60.0 s` exact master)
- **Visual Mix Target (Zero Panel Monotony):**
  - **~58% Living Panels:**
    - 2 × Infinite Manga Page Camera Flights (`page_sekigahara.png`, `page_kyoto_duel.png`), OpenCV gutter-segmented into `pages_layout.json` (Right-to-Left manga reading order) with active-panel Z-lift, dimming, and whip-pan blur.
    - 4 × 2.5D Depth-Sliced Hero Panels (`hero_musashi_eyes.png`, `hero_ronin_walk.png`, `hero_strike_pose.png`, `hero_stillness_final.png`) with foreground/background separation, inpainted backing plates, optical rack focus, depth-sorted rain/mist/ash, and behind-character kinetic SFX.
  - **~42% Vibe-Matched World Visuals:**
    - Atmospheric GLSL Cutaways (rain hammering dark stone ripples, organic sumi-e FBM ink blooming in water, wind-swept silver pampas grass).
    - Volumetric 2D Shadow Theater (layered silhouette pines/grass + lone swordsman facing seventy silhouettes under raymarched volumetric moonlight/lightning shafts).
    - Living World Artifact (animated ink-drawn parchment map of western/central Japan tracing Mimasaka → Sekigahara → Kyoto → Ichijoji with hanko crimson seals).
    - Historical Public-Domain Sumi-e Plate (*Miyamoto Musashi Self-Portrait*, c. 1640s, Wikimedia Commons, unified to our exact ink/paper grade).

## 2. Ink, Paper & Single-Accent Palette Lock
- `ink_dark`: `#11100E` (warm rich sumi obsidian, ~6% luminance — never `#000000`)
- `ink_mid`: `#3A352E` (dry-brush charcoal wash)
- `paper_tone`: `#E8E1D1` (aged Japanese washi / deluxe manga edition, ~88% luminance — never `#FFFFFF`)
- `paper_shadow`: `#C8BEA7` (aged paper crease / gutter tone)
- `accent`: `#B8201E` (hanko-seal arterial crimson — strictly ≤ 15% of frame area until the 0:45 climax strike)

## 3. 2-Font Lock (Headless Linux Verified)
- **Font A (Editorial Serif + Japanese Calligraphy):** `ShipporiMincho` (`ShipporiMincho-Regular.ttf`, `ShipporiMincho-ExtraBold.ttf`)
- **Font B (Clean Grotesk):** `Inter` (`Inter.ttf`)
- Zero fallback to `DejaVu`, `Liberation`, or `FreeSans`. Verified programmatically via Playwright `document.fonts` + FontFaceSet check.

## 4. Audio World & Tension Architecture
- **Narrator:** Intimate, grounded, slightly weary male storyteller (`en-US-AndrewMultilingualNeural` or `en-US-GuyNeural` / Gemini expressive TTS test — auditioned & pronunciation-verified via `faster-whisper`).
- **Pronunciation Lock List:** `Sekigahara`, `Takezo`, `Mimasaka`, `Kyoto`, `Ichijoji`, `Musashi`.
- **5-Layer Soundscape:**
  1. Expressive VO (80Hz HPF, warm compression, subtle de-ess)
  2. Continuous location ambience (rain on wet stone, mountain wind, distant cicada/grass rustle)
  3. Dynamic minimal score (deep shamisen/cello-like bowed drone, low taiko heartbeat, sudden 0.9s + 1.8s dead-silence drops)
  4. Narrative Foley (muddy footsteps, cloth rustle, water drip, sword draw metallic hiss, ink brush scrape, breath exhale)
  5. Frame-exact impact SFX (sub-bass recoil drop, razor slash ring, thunder crack, wooden clack ending)
- **Master Target:** `-14.0 LUFS (±0.5 LU)`, True Peak `≤ -1.0 dBTP`, `48 kHz` stereo.
