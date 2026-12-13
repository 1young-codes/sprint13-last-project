# General-Purpose Snapshot Caption Rules (No Style/Trigger Words)

Describe the provided real photograph objectively in natural English. Return a JSON object with three length versions (`short`, `medium`, `long`) describing the exact same scene.

## What to include
- **Main subject(s)**: concrete object, food, person, shop, or street scene, including visible materials, surfaces, colors, and spatial arrangement.
- **Setting and background**: table, counter, shelves, indoor room, sidewalk, storefront, or weather/time of day visible in the frame.
- **Framing and angle**: close-up, medium shot, wide view, overhead, eye-level, or slightly angled.
- **Lighting**: window daylight, overhead indoor fluorescent or warm lighting, overcast daylight, evening or night street lights, shadows, and reflections.
- **Readable text**: transcribe short prominent text if clearly legible; ignore tiny, distant, or partial text.

## Length targets
- `short`: 1 sentence, 15 to 28 words. Direct, natural prompt style (subject + setting + lighting).
- `medium`: 2 to 3 sentences, 35 to 55 words. Adds material/surface cues, framing, and surrounding context.
- `long`: 4 to 5 sentences, 65 to 95 words. Detailed spatial layout, background elements, lighting direction, and visible surface details.

## Strictly forbidden words and habits
Do NOT mention camera devices, photographic quality, or style buzzwords — we want the model to learn the optical look unconditionally from the pixels without needing style words in prompts.
- NEVER use: `iPhone`, `smartphone`, `phone camera`, `candid`, `snapshot`, `amateur`, `realistic`, `photorealistic`, `hyperrealistic`, `naturalistic`, `sharp`, `crisp`, `high detail`, `high resolution`, `4k`, `8k`, `raw photo`, `unedited`, `real life`, `authentic`, `depth of field`, `bokeh`, `film grain`, `HDR`.
- Do NOT add instructions ("make it look like...", "restore..."), aesthetic judgements ("beautiful", "stunning", "cozy", "aesthetic"), or brand guesses not visibly written in the image.
- Keep each caption as a single continuous paragraph with no line breaks.
