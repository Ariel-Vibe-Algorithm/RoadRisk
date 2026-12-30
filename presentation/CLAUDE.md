# Demo-day presentation: context for Claude

Demo day is 6.1.2027, five minutes on stage, in Hebrew. All code freezes on the evening of 4.1; nothing changes on 5.1.
Answer the team in Hebrew. The four speakers are Noam (product), Omer (design), Tal (data) and Aviv (code).

## Which version

- **`deck/` ("הדרך הביתה") is the current deck.** Edit only this one unless someone names another.
- `archive/` holds earlier directions, for ideas. These were liked: "3,120 נקודות" (`dots`), "נסיעה אחת" (`one-drive`) and "הגעת?" (`hagata-*`). The current deck merges those three. "המפה" and "מבחן תיאוריה" were rejected as presentations.
- Archive decks share files: `three.min.js`, `opening.mp4`, room videos and Heebo from `deck/`; the old app and shell from `archive/_shared/`. Renaming those in `deck/` breaks the archive.
- The old decks each had their own cut of the opening video. Here they all play the current one.

## Run and check

- `python presentation/start.py` (or `... start.py archive/dots`). Set `NO_BROWSER=1` to only serve; `PORT` changes the port.
- Do not use `file://` (the app fetches `data.json`) or plain `python -m http.server` (no Range support, so the room video cannot jump to its last frame on slide 14).
- `#s7` in the URL opens slide 7. In the console, `Deck.go(6, true)` does the same (zero-based) without the transition.
- After an edit: open every slide you touched at 1920×1080 and one smaller size, step in from the previous slide **and** back from the next, and check that the console is clean.

## How `deck/` is built

No build step and no dependencies. The stage is a fixed 1920×1080 box, scaled to the window.

- `index.html`: all slides. On-screen text is in the HTML at the top (`class="t" data-s="<slide id>"`). `Deck.steps` lists the slides in order with their speaker notes; **the notes are the script** (key N). `Dots` draws the dot slides on a canvas; the night road is three.js.
- `shell.js`: keys, opening video, notes panel, and the message bridge to the app.
- `data.js`: `window.RR_DATA`, same content as `docs/app/data.json`. `app/`: the live app, in an iframe.
- `img/`: the room videos. `pass-a` / `pass-b` are cars passing by; `arrive` is the arrival.

| # | id | Speaker | What |
|---|---|---|---|
| 1 | opening | video | dull title on purpose, click plays the 37 s film |
| 2 | wait | Noam | the dark room: someone waits for "הגעתי" |
| 3 | start | Noam | the night road; every light is an accident |
| 4 | toll | Noam | 1,154 in one year |
| 5 | map | Omer | 3,120 segments |
| 6 | top | Omer | 44% on 10% of segments |
| 7 | hours | Omer | same road, different hour |
| 8 | test | Tal | guess / simple rule / our model |
| 9 | limit | Tal | more accidents ≠ more dangerous road |
| 10 | miss | Tal | road 98, a miss |
| 11 | wait2 | Aviv | back in the room, another "הגעת?", leads into the app |
| 12 | driver | Aviv | live app |
| 13 | home | silence, then Noam | the arrival; one click, then about 14 s by itself |
| 14–16 | qr, demo, end | Noam | questions time, not part of the five minutes |

### Updating the app inside the deck

`deck/app/index.html` is `docs/app/index.html` plus the changes in `deck/app-changes.patch`: local fonts, model and roads as scripts, phone layout inside the iframe, and the bridge (`{rr:"show"|"entry"|"find"}` in, `{rr:"ready"|"state"|"key"}` out). When `docs/app/` changes, copy it over, re-apply the patch, copy `data.json` / `match.js` / `model.js`, and regenerate `model.bin.js` / `roads.bin.js` if the binaries changed. Then regenerate the patch.

## Decisions already made

Do not reverse these without asking the person you work with; if they want to, it is a team decision.

- **The slides strengthen the speaker, they do not repeat them.** Nobody reads a slide aloud.
- On-screen sentences were once cut to almost nothing and then restored on request. Do not shorten them again.
- Tone: fear, relief, and wanting nothing to happen. Told from the side of whoever waits at home. Not childish, no gimmicks, no comic style, no flight board, no text on top of text.
- Numbers must be something you see, not only read.
- The script is spoken to an audience, theatrical, in full clear sentences. Very short fragments were rejected as unclear.
- No slide or line about reporting to the Ministry of Transport or other organisations, and the "אני מארגון" mode is not shown.
- Opening film: keep the yellow look, the timing, the jokes and the English licence plates. The ending has only a swoosh and a pop.

## What we may and may not claim

- Every number comes from the repo (`models/roadrisk_severe_metrics.json`, `models/roadrisk_report.json`). Never invent one.
- The model predicted 92% of the **total number** of severe accidents in 2024. Never "identified 92% of accidents".
- The gain over the simple rule is small (PR-AUC 0.098 vs 0.092). Say so. 34.5% / 5% is not an advantage of the model.
- There is no traffic volume. Never say a road is "safe" or "dangerous for you".
- The person who waits at home is a story. Never claim the app prevented an accident.

## Still open

- Omer has not confirmed the lines on slides 5–7, nor Noam the opening and closing lines.
- On slides 3, 4, 9, 10 and 13 the spoken line nearly repeats the screen. Suggested: shorten the spoken line, not the screen.
- A full timed rehearsal with sound has not been done. Target is 4:40.
- The team footage, driver and pedal clips in the opening film are placeholders. The last two carry a Kling watermark.
- `RoadRisk(New)/docs/DEMO_TASKS.md` and `DEMO_PLAN.md` describe an earlier running order (it included "אני מארגון"). For the slides, this file wins.

## Opening film (`video-source/`)

- `python build.py frames 201 480` draws single frames into `options/V/` for a quick look (0-based, 30 fps); `python build.py` makes the full `opening.mp4`. Then copy it over `deck/opening.mp4`. Needs Node 20+, FFmpeg, and `pip install opencv-python-headless numpy scipy`.
- Text is in `options/V/edit.json`, drawing in `options/V/design.js`. `NOTES-v8.md` documents the older base (`render.cjs`) that this builds on; its frame table is out of date.
- Replacing a person's clip means updating the file name in `build.py` **and** the mask, freeze frame and centre in `portraits.json`.

## Working together

One branch and one PR per change, approved by another member. Keep to your speaker's slides where possible: `index.html` is one file and has long lines, so two people editing the same slide will conflict. Large media does not belong in every commit: replace a video once it is final, not per draft.
