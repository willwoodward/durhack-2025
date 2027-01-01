# Clap Collider

[![DurHack X: Overall Winner](https://img.shields.io/badge/DurHack%20X-Overall%20Winner-gold)](https://devpost.com/software/clap-collider)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://willwoodward.github.io/durhack-2025/)
[![GitHub stars](https://img.shields.io/github/stars/willwoodward/durhack-2025?style=flat)](https://github.com/willwoodward/durhack-2025/stargazers)

Make music with your body. Clap, raise your hands and sweep your arms in front of a webcam to build drum loops and play chords, all in the browser.

**[Try it live!](https://willwoodward.github.io/durhack-2025/)**

This project was the overall winner of [DurHack X](https://devpost.com/software/clap-collider) (2025). It was built in 24 hours by [Will](https://github.com/willwoodward), [Jacob](https://github.com/JacobWrenn), [Tom](https://github.com/TomMann937) and [Sam](https://github.com/SamuelNokes), with the code as submitted on the [`submission`](https://github.com/willwoodward/durhack-2025/tree/submission) branch. This version has some small performance improvements to enable it to run on more devices.

## How to play

There are two modes. You start in **drum mode**.

### Drum mode

Perform a rhythm, then pause. After 2 seconds the rhythm is quantised to a 16-step bar and loops. Clapping plays a kick drum, raising your left hand plays a snare, and raising your right hand plays a hi-hat.

Each sound has its own loop, so you can layer them: record a snare pattern, then a hi-hat pattern on top.

### Note mode

The screen is split into 8 horizontal bands, and the height of each hand picks what plays. The left hand plays chords, and the right hand plays a melody. Drum loops keep playing in the background.

### Switching modes

Swipes only register with the other hand out of view. Sweeping your right hand to the side switches to note mode, and your left hand to the side switches to drum mode.

### Buttons

- **Stop** silences everything and clears the loops.
- **Effect** fires the clap animation.
- **Legacy** puts the video inside a retro monitor.

## Running it

To run it locally, serve the `app` folder over `localhost`, since browsers only allow camera access on `localhost` or `https`:

```bash
cd app
python3 -m http.server 8000
```

Open <http://localhost:8000>, allow camera access, and click anywhere on the page once so the browser lets audio play. It works best in Chrome, with your whole upper body in shot.

## How it works

```
webcam → MediaPipe Pose → gesture detectors → ClapCollider → Strudel
```

1. **`pose.js`** runs Google's [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) on each camera frame, on the GPU through WebAssembly and WebGL. It returns 33 body landmarks per frame, and only the wrists are used.
2. **`gestures.js`** turns wrist positions over time into events. Each detector is a small state machine:
   - **Clap:** the wrists come close together after having been apart, held for 3 frames.
   - **Swipe:** sustained horizontal movement of one hand.
   - **Section:** a hand settles in one of the 8 bands.
   - **Hand raised:** a hand enters the top half of the frame.

   Swipes are held back for 150 ms and dropped if a clap lands at the same moment, since your hands also move sideways when you clap.
3. **`music.js`** records the timing of each gesture, quantises it into a 16-step pattern once you pause, and builds a [Strudel](https://strudel.cc) pattern for the drums, chords and lead.
4. **`main.js`** wires it together and drives the UI.
5. **`service-worker.js`** caches the app, the model and the sounds on your first visit, so after that it works offline.

All the detection thresholds are at the top of `gestures.js`.

### Changes since the hackathon

At DurHack, pose detection ran in a separate Python server (MediaPipe with OpenCV). The browser sent every webcam frame to it as a JPEG over a WebSocket and got gesture events back. Everything now runs in the browser: detection happens on the frame where you move, the app is a static page, and no video leaves your machine. The gesture logic and thresholds are a direct port of the original Python detectors, so it plays the same. The drum sounds now load up front so the first hit is on time, and everything is cached after your first visit, so it works offline.

## Project layout

```
.github/workflows/deploy.yml   publishes app/ to GitHub Pages
docs/demo.gif                  README demo
app/
├── index.html
├── styles.css
├── main.js            UI and wiring
├── pose.js            webcam + MediaPipe Pose
├── gestures.js        gesture detectors
├── music.js           rhythm quantising + Strudel music
├── service-worker.js  offline caching
└── assets/
```
