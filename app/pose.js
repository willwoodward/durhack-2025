import {
  FilesetResolver,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/wasm";
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";

async function createLandmarker() {
  const vision = await FilesetResolver.forVisionTasks(WASM);
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL, delegate },
    runningMode: "VIDEO",
    numPoses: 1,
  });

  try {
    return await PoseLandmarker.createFromOptions(vision, options("GPU"));
  } catch (err) {
    console.warn("GPU unavailable, running pose detection on the CPU", err);
    return PoseLandmarker.createFromOptions(vision, options("CPU"));
  }
}

export async function trackPose(video, onPose) {
  const loading = createLandmarker();
  video.srcObject = await navigator.mediaDevices.getUserMedia({ video: true });
  const landmarker = await loading;

  let lastFrame = -1;
  const loop = () => {
    if (video.readyState >= 2 && video.currentTime !== lastFrame) {
      lastFrame = video.currentTime;
      const { landmarks } = landmarker.detectForVideo(video, performance.now());
      onPose(landmarks[0] ?? null, Date.now() / 1000);
    }
    requestAnimationFrame(loop);
  };
  loop();
}
