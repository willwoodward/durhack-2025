import { trackPose } from "./pose.js";
import { GestureTracker } from "./gestures.js";

const video = document.getElementById("live-stream");
const instrument_html = document.getElementById("instrument");
const note_html = document.getElementById("note");
const bpm_html = document.getElementById("bpm");
const video_container = document.getElementById("video-container");
const topLeftBox = document.getElementById("top-left-box");
const topRightBox = document.getElementById("top-right-box");
const stop_button = document.getElementById("stop_button");
const effect_button = document.getElementById("effect_button");
const legacy_button = document.getElementById("legacy_button");

navigator.serviceWorker?.register("service-worker.js");

const collider = new ClapCollider();
collider.start();

const gestures = new GestureTracker();

trackPose(video, (landmarks, time) => {
  gestures.update(landmarks, time).forEach(handleGesture);
}).catch((err) => console.error("Could not start pose tracking:", err));

function pulse() {
  const pulseDiv = document.createElement("div");
  pulseDiv.classList.add("pulse");
  document.body.appendChild(pulseDiv);
  setTimeout(() => pulseDiv.remove(), 600);
}

function flash(box) {
  box.animate(
    [
      { backgroundColor: "rgba(0, 0, 0, 0.5)" },
      { backgroundColor: "rgba(0, 0, 0, 0.5)", offset: 0.3 },
      { backgroundColor: "rgba(0, 0, 0, 0.1)" },
    ],
    { duration: 700, easing: "ease-out" }
  );
}

legacy_button.onclick = () => {
  video_container.classList.toggle("legacy");
  video_container.classList.toggle("normal");
};

effect_button.onclick = pulse;

stop_button.onclick = () => collider.stop();

function handleGesture({ name, onset, offset, metadata }) {
  if (name === "left_hand_upper") flash(topLeftBox);
  if (name === "right_hand_upper") flash(topRightBox);
  if (name === "clap") pulse();

  collider.handleEvent(name, onset, offset, metadata);

  instrument_html.textContent = "Drums";
  note_html.textContent = "Note: " + name.toUpperCase();
  bpm_html.textContent = "BPM: 120";

  if (name === "right_swipe_right_to_left") {
    toggleNoteOverlay(true);
  } else if (name === "left_swipe_left_to_right") {
    toggleNoteOverlay(false);
  }
}

const numLines = 7;
const overlayLines = [];
for (let i = 0; i < numLines; i++) {
  const line = document.createElement("div");
  line.className = "overlay-line";
  line.style.top = `${((i + 1) / (numLines + 1)) * 100}vh`;
  line.style.display = "none";
  video_container.appendChild(line);
  overlayLines.push(line);
}

function toggleNoteOverlay(show) {
  collider.setNoteMode(show);

  overlayLines.forEach((line) => {
    line.style.display = show ? "block" : "none";
  });
  topLeftBox.style.display = show ? "none" : "block";
  topRightBox.style.display = show ? "none" : "block";
}
