# 📸 Cameraman Palmimo

[日本語](README.ja.md) | **English**

![Cameraman Palmimo: finds people, frames everyone with its head, and shoots when the whole group smiles](docs/hero-en.png)

A [Palmimo Portal](https://github.com/Jizai-inc/palmimo-app-template) app that turns Palmimo into a group-photo cameraman.

> Palmimo speaks Japanese, and the photo gallery is in Japanese too. Every spoken line is in `lines.py`, so you can rewrite them in one place.

![How one party is shot: call out → survey → frame → shoot → pose shot → gallery](docs/flow-en.png)

1. **Call out**: When nobody is around, it looks around, waves, and calls out "Group photo, anyone?"
2. **Survey**: Once someone has stayed in view for 1.5 seconds, it turns its head left and right to see the whole group and count how many people there are and how far they spread. People cut off at the edge of the frame are still counted
3. **Frame**: By default it **doesn't walk; it centers the group by moving only its head (the camera)**. If not everyone fits, it asks people to step back a little or squeeze in. Only when a guest says "**歩いて撮って**" ("walk and take the photo", with `OPENAI_API_KEY` set) does it step back until everyone fits and turn its whole body for that party (see [Walking to frame](#walking-to-frame)). If one person at the edge is standing apart, it says "the person on the left…"; if everyone is spread out, it says "everyone, squeeze in"
4. **Shoot**: It counts down "3, 2, 1" while changing expressions, and waits until everyone smiles with their eyes open. It keeps shooting while it says "Say cheese!", then keeps the best frame in this order: **everyone in the picture → nobody blinking → smiles → no blur**
5. **Retake**: If someone blinked or was left out, it says "One more!" and shoots again
6. **Wrap up**: It puts the photo in the gallery, claps, and tells people to view the photos from the gallery's QR code. If it walked for that party, it undoes the turn and the steps it took. It won't start the next shoot until the party it just photographed has left

### When things go wrong

- **If the legs are under strain** (the SDK's overload or low-voltage protection kicks in), it stops walking for that round and shoots from where it is. It remembers how far it failed to get back and takes that off the number of steps it may take next round (erring on the side of not falling off the table)
- **If the neck is resting because it got hot**, it turns its whole body to aim left and right
- **If an unexpected error happens**, it gives up on that round only, recovers, and waits for the next guests (it stops after 3 in a row)
- **If the camera shows nothing**, it says so out loud
- Right after moving its head or body, it throws away one frame (so it never judges from a frame exposed while moving)
- **If it can't start**, it writes what to do next in the Portal log (another app is using the camera, servo power or USB, the face display, and so on)
- **If storage is full**, it says so instead of shooting (it also warns at startup when less than 300 MB is free)
- **At venues where the clock is wrong** (no network), photos still line up in the order they were taken. When the date looks wrong, no date is printed on the photo
- **When you press "Stop"**, it cuts servo torque first. Even in the middle of calibration, neither the head nor the legs move after that

### Facing people

While waiting, it points its head at the middle of the people it can see. For people too far to the side for the head, it turns its whole body (up to 100° from the front). If it sees nobody for 6 seconds, it sweeps its head all the way left and right to look for people. When calling out, it also looks around and turns toward anyone it finds before speaking.

### Pose shots and reviews

It takes `shots` photos per party (2 by default). The first photo waits for everyone to smile with their eyes open. From the second one on, it gives a pose prompt such as "Everyone, peace sign!" or "Make a big heart with both hands!" and shoots the pose (pose shots don't wait for smiles, so a surprised face works too). After each photo, it says one thing that went well (only true things, based on smiles, eyes, centering and brightness, and never the same thing twice to the same party). If the party leaves partway through, it stops there.

### Walking to frame

Palmimo doesn't walk by default (so it never wanders across the table). It frames the shot within the range its head can turn.

With `OPENAI_API_KEY` set, it listens through the microphone only while waiting for people and while framing. When someone says "**歩いて撮って**" (anything containing 歩いて, "walk"), it answers "わかった！ 歩いて撮るね！" (Got it, I'll walk!) and walks to frame that party only (up to `max_back_steps` steps back, and turning its body where the head can't reach). When the group doesn't fit, it mentions once per party that you can ask it to walk. After the shoot it returns to its spot, and the next party is framed with the head only again.

- What it hears is sent in 3-second clips to OpenAI transcription (`gpt-4o-mini-transcribe`), only when there seems to be a voice (not silence) and never while Palmimo itself is speaking. It doesn't listen while shooting or while waiting for the party to leave
- Without a key, the microphone is never used and it never walks
- The loudness threshold (`MIN_RMS` in `listen.py`) has not been tuned on the real robot

### AI director (everything works without it)

Put `OPENAI_API_KEY` in the Portal environment variables and an OpenAI model (`gpt-5.4-mini` by default; change it with the `model` parameter) looks at the camera image and directs the shoot.

- Before shooting: it suggests one pose that fits `style` (the kind of photo you want, for example "like a graduation photo"). The AI also decides whether the pose is one to shoot with a smile (for "look cool", it doesn't wait for smiles)
- After shooting: it says what went well and a pose to try for the next photo (which becomes the next pose prompt)

Shooting never stops to wait for the AI. If there is no answer within 10 seconds, no network, or a wrong key, that round goes on with the offline reviews and pose prompts; after 3 failures in a row, it stops using the AI. The only thing sent is a shrunk camera image (768 px wide), and it is not stored. Without a key, nothing is sent.

### How it talks and judges

The lines are cute and friendly ("Taking a photo! Everyone, gather round!", "Got all 3 of you! Such great smiles!"). They are all in `lines.py`.

- Before a shot, a hint ("the person on the left…") is followed by a short pause after it finishes speaking, and the same hint is given at most twice
- Throwaway remarks ("It's a bit dark", "Bigger smiles", and so on) are dropped if it is still saying the previous line, so stale hints are never played late. "Say cheese!" cuts off whatever it is saying
- Blinks are judged against each person's usual eye opening. That way the best smile of someone whose eyes narrow when they laugh doesn't get retaken as a blink
- Losing a face for a single frame doesn't restart the decision to start shooting

## Viewing the photos

![The gallery on a phone (the photos were taken by the test run scripts/rig.py)](docs/gallery-en.png)

On a phone on the same Wi-Fi, open the link on the app's Portal screen (`http://<Palmimo's IP>:8088/`).
A QR code is also printed in the Portal log, so the first person can scan that. The QR at the top right of the page is made from the address the page was opened at, so you can show it straight to others.

- The latest photo is shown large, and new photos are added automatically (the page is never reloaded, so you aren't thrown back while zoomed in)
- Show the **QR code** at the top right of the page and others can open it too
- **Opening "Palmimo's eye view" shows a big photo QR next to the live image.** Put the eye view on a monitor at an exhibition and people can scan it right after their photo (Palmimo's face display can only draw its built-in expressions, so the QR can't go there)
- Long-press (right-click on a PC) or tap "保存" (Save) to save a photo
- The list uses thumbnails, so it stays light on phones
- Tap **"Palmimo の目を見る"** (see Palmimo's eye view) to see what it is doing right now (surveying, framing…) and what it sees. Face boxes are **green = smiling, yellow = not yet, red = eyes closed**. Handy at exhibitions to show people how it works (it only streams while open)

Photos of the same party are grouped like "2 組目（3 枚）" (party 2, 3 photos), and each photo carries its pose prompt and Palmimo's comment. The "写真をぜんぶまとめて保存（zip）" (save all photos as a zip) link at the bottom of the page lets you take every photo home (for organizers).

## First checks on the real robot (in this order)

0. **Start it the first time somewhere with internet**: the Japanese voice model (about 38 MB) is downloaded automatically the first time it speaks (not needed after that). If the venue is offline, start it once beforehand with `mode=check`. Speech uses piper-plus 1.13.0 (2.x can't be loaded by SDK 0.1.5 and there is no voice; it is pinned in `pyproject.toml`)

- **The English pronunciation data (NLTK) is bundled** (`models/nltk_data/`). The Japanese voice model asks for it at startup and the SDK tries to fetch it from GitHub, but startup fails if Palmimo can't reach it. The `piper voice (lang=en) is unavailable` warning in the log is about the English voice and doesn't affect the Japanese lines
- **Smile and blink detection need `libegl1` and `libgles2`** (system libraries that MediaPipe's expression model loads on Linux). On machines without them, this is logged at startup, the check's "表情モデル" (expression model) item is NG, and it shoots with face detection only (no waiting for smiles, no retakes for blinks). To install them on Palmimo: `sudo apt install -y libegl1 libgles2`
1. **`mode=check` (inspection)**: tries voice → face display → camera → face detection → head (right, left, up, down) → legs (one step back and return) → saving a photo, in that order. If one person stands in front, it also checks automatically that the head moved the expected way. Results go to the Portal log and `/status.json` as `OK / NG / 目視` (check by eye). After the check, torque is cut and the gallery stays open until "Stop", so scan the QR on a phone and check that the photo shows up
2. **`mode=calibrate`**: measures the camera's field of view and which way the head and body turn, following the steps below. Always do this if the check says "首の向きが逆かも" (the head may be turning the wrong way)
3. **`mode=run` + `debug` on**: shoot for real and check "what it saw and how it decided" in the gallery's `/debug` (decision log). The three survey directions, the count and width, why the framing was settled, and the score of every frame shot are listed newest first, as images with face boxes
4. If all is well, turn `debug` off and go live

Set `max_back_steps` **after looking at the distance to the edge of the table** (one step is about one second). The check also takes one step back (set it to 0 to not walk at all).

## Once at the start: calibration

The camera's field of view, and which way the view moves when the head or body turns, are measured on each robot.

1. Start the app with the Portal parameter `mode` set to **calibrate**
2. One person stands in front of Palmimo. Palmimo moves its head up, down, left and right, turns its body a little, and measures
3. When it says "測れました！ 画角は横○度…" (measured! horizontal field of view is … degrees), you're done. Set `mode` back to **run** and start it

It runs on estimates without calibration, but the framing may overshoot or turn the wrong way.
The result is saved to `~/.local/share/<app ID>/calibration.json`.

## Parameters

| Name | Default | Meaning |
|---|---|---|
| `mode` | run | run = shoot, calibrate = calibration, check = inspect the robot |
| `max_back_steps` | 3 | Most steps backwards for a party that asked it to walk (about 1 second each). **Pick a number that won't walk it off the table**. It doesn't walk otherwise |
| `min_people` | 1 | Start shooting at this many people or more |
| `smile_threshold` | 0.5 | Lower it if people are smiling but the shutter doesn't fire |
| `smile_timeout` | 8 | Longest wait for smiles (seconds) |
| `max_retakes` | 1 | Most retakes for blinks or people left out |
| `barker_interval` | 40 | Seconds between call-outs. 0 turns them off |
| `resolution` | full | full = 2592x1944. Use half if it feels sluggish |
| `stamp` | on | Print the date at the bottom right of photos |
| `keep_hours` | 0 | Delete photos older than this automatically (hours). 0 never deletes. For events, something like 12 |
| `hide_live` | off | When on, "Palmimo's eye view" (the live camera image) isn't served; only photos are shown. For venues where some people don't want to be filmed |
| `shots` | 2 | Photos per party. From the second one, it shoots with a different pose |
| `style` | みんなが楽しそうな、自然な記念写真 (a natural group photo where everyone looks happy) | The kind of photo you want (used when `OPENAI_API_KEY` is set) |
| `model` | gpt-5.4-mini | OpenAI model for the AI director (must read images). Answers slower than 10 seconds are skipped, so a fast mini model is recommended |
| `debug` | off | Keep a decision log, viewable at the gallery's `/debug` (always on during check and calibration) |

## Files

| File | Role |
|---|---|
| `palmimo.toml` | Portal manifest |
| `palmimo.toml.i18n.json` | English descriptions for the manifest and Japanese tag names (picked by Portal's UI language) |
| `main.py` | Startup, mode switching, cleanup |
| `cameraman.py` | Behavior (calling out, surveying, framing, shooting, calibration) |
| `lines.py` | **Palmimo's lines**. Edit only this file to change how it talks |
| `check.py` | Robot inspection (`mode=check`) |
| `listen.py` | Listening for "歩いて撮って" (only with a key: microphone → OpenAI transcription) |
| `director.py` | AI director (pose suggestions and reviews, only with a key) and the offline reviews |
| `vision.py` | Face detection (OpenCV YuNet) and smiles/blinks (MediaPipe FaceLandmarker blendshapes) |
| `photo.py` | Scoring photos (people count, blinks, smiles, blur) and saving them |
| `feed.py` | Camera wrapper that only returns frames taken after movement has finished |
| `status.py` | The current state and the "Palmimo's eye view" image |
| `gallery.py` | Serves the photo list (with a QR code, read-only) |
| `calibration.py` | Reading and writing calibration values |
| `models/` | Two models, bundled so it works without the venue's network |
| `docs/` | README images, built from `docs/src/*.html` with `scripts/render_docs.sh` |
| `tests/` | Tests that check behavior in a simulated world of robot and camera |

## Startup self-check

At startup it measures the camera frame rate and the time face detection takes, and reports them in the Portal log and the gallery's `/status.json`.
If it is slow (under 2 fps, or detection over 500 ms), set `resolution` to `half`.

## Development

```bash
uv sync
uv run pytest            # behavior, scoring, gallery and manifest tests (no models or hardware needed)
uv run python main.py --local   # check face detection and the flow with the Mac webcam (no robot movement)
# The run closest to the real robot: runs main.py with the SDK's real Palmimo (motions, neck, protection,
# getting up, cleanup), the real speech synthesis and the real expression model.
# Only the servos and the camera are fakes (the scene moves with the head and body direction)
uv run python scripts/rig.py --face face.jpg --people=-8,0,8 --mode run --seconds 90 -- --shots 3
uv run python scripts/rig.py --face face.jpg --people=-8,0,8 --stuck-neck   # a neck that doesn't move
uv run python scripts/rig.py --face tests/fixtures/face.jpg --people=-6,0,6 --cycle 45,20 --seconds 600 -- --shots 2   # 10 minutes of parties coming and going (memory is watched too)
```

Besides the tests, CI checks that the dependencies install on Palmimo (Raspberry Pi 5, aarch64, Python 3.13) without building anything from source.

## Notes

- The manifest declares an icon (`thumbnail = "📸"`) and categories (`tags`); English descriptions for Portal's English UI are in `palmimo.toml.i18n.json`. If an older Portal refuses to install it with "unknown top-level key(s): ['tags', 'thumbnail']", update Portal ([spec](https://github.com/Jizai-inc/palmimo-devkit/blob/main/doc/reference/app-manifest.md))
- Anyone on the same LAN can see the photos (no login). Use `keep_hours` to delete them automatically, or delete `~/.local/share/<app ID>/photos/` after the event
- Read the Palmimo DevKit [safety notes](https://github.com/Jizai-inc/palmimo-devkit#-safety) before running it. It walks backwards when asked to walk and during the check (`mode=check`), so watch the edge of the table

## License and models

- `models/face_detection_yunet_2023mar.onnx`: [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT)
- `models/face_landmarker.task`: [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Apache-2.0)
