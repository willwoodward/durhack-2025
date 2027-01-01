// Times are Unix seconds, as music.js expects.

const LEFT_WRIST = 15;
const RIGHT_WRIST = 16;

const MIN_VISIBILITY = 0.5;

const CLAP = {
  closeDistance: 0.4,
  apartDistance: 0.4,
  minVisibility: 0.7,
  stableFrames: 3,
  cooldown: 0.1,
};

const SWIPE = {
  minVelocity: 0.3,
  minDistance: 0.15,
  stableFrames: 3,
  cooldown: 0.5,
  maxOtherHandVisibility: 0.6,
};

const SECTIONS = { count: 8, holdTime: 0.2, cooldown: 0.2 };
const UPPER = { holdTime: 0.1, cooldown: 0.3 };

const RESOLVER = {
  swipeDelay: 0.15,
  clapWindow: 0.2,
  clapMemory: 1,
};

const wristOf = (hand) => (hand === "left" ? LEFT_WRIST : RIGHT_WRIST);

const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

const sectionOf = (y, count) =>
  Math.min(Math.max(Math.trunc(y * count), 0), count - 1);

class Detector {
  constructor(cooldown) {
    this.cooldown = cooldown;
    this.lastFired = -Infinity;
  }

  ready(t) {
    return t - this.lastFired >= this.cooldown;
  }

  fire(t, name, onset, metadata) {
    this.lastFired = t;
    return { name, onset, offset: t, metadata };
  }
}

class ClapDetector extends Detector {
  constructor() {
    super(CLAP.cooldown);
    this.wasApart = true;
    this.reset();
  }

  reset() {
    this.closeFrames = 0;
    this.apartFrames = 0;
    this.onset = null;
  }

  detect(landmarks, t) {
    const left = landmarks[LEFT_WRIST];
    const right = landmarks[RIGHT_WRIST];

    if (
      !this.ready(t) ||
      left.visibility < CLAP.minVisibility ||
      right.visibility < CLAP.minVisibility
    ) {
      this.reset();
      return null;
    }

    const d = distance(left, right);

    if (d < CLAP.closeDistance) {
      if (this.closeFrames === 0) this.onset = t;
      this.closeFrames++;
      this.apartFrames = 0;
    } else if (d > CLAP.apartDistance) {
      this.apartFrames++;
      this.closeFrames = 0;
      this.onset = null;
    }

    if (this.apartFrames >= CLAP.stableFrames) this.wasApart = true;

    if (this.closeFrames >= CLAP.stableFrames && this.wasApart) {
      const onset = this.onset ?? t;
      this.wasApart = false;
      this.reset();
      return this.fire(t, "clap", onset, { distance: d });
    }
    return null;
  }
}

class SectionDetector extends Detector {
  constructor(hand) {
    super(SECTIONS.cooldown);
    this.hand = hand;
    this.section = null;
    this.enteredAt = null;
    this.fired = false;
  }

  detect(landmarks, t) {
    const section = sectionOf(landmarks[wristOf(this.hand)].y, SECTIONS.count);

    if (section !== this.section) {
      this.section = section;
      this.enteredAt = t;
      this.fired = false;
      return null;
    }

    const held = t - this.enteredAt;
    if (held >= SECTIONS.holdTime && !this.fired && this.ready(t)) {
      this.fired = true;
      return this.fire(t, `${this.hand}_section_detector`, this.enteredAt, {
        hand: this.hand,
        section,
        time_in_section: held,
      });
    }
    return null;
  }
}

class UpperDetector extends Detector {
  constructor(hand) {
    super(UPPER.cooldown);
    this.hand = hand;
    this.inUpper = false;
    this.enteredAt = null;
    this.fired = false;
  }

  detect(landmarks, t) {
    if (sectionOf(landmarks[wristOf(this.hand)].y, 2) !== 0) {
      this.inUpper = false;
      return null;
    }

    if (!this.inUpper) {
      this.inUpper = true;
      this.enteredAt = t;
      this.fired = false;
      return null;
    }

    const held = t - this.enteredAt;
    if (held >= UPPER.holdTime && !this.fired && this.ready(t)) {
      this.fired = true;
      return this.fire(t, `${this.hand}_hand_upper`, this.enteredAt, {
        hand: this.hand,
        section: 0,
        quadrant: this.hand === "left" ? "top-left" : "top-right",
        time_in_section: held,
      });
    }
    return null;
  }
}

class SwipeDetector extends Detector {
  constructor(hand, direction) {
    super(SWIPE.cooldown);
    this.hand = hand;
    this.direction = direction;
    this.sign = direction === "left_to_right" ? 1 : -1;
    this.prev = null;
    this.reset();
  }

  reset() {
    this.frames = 0;
    this.travelled = 0;
    this.onset = null;
  }

  detect(landmarks, t) {
    if (!this.ready(t)) return null;

    const wrist = landmarks[wristOf(this.hand)];
    const other = landmarks[wristOf(this.hand === "left" ? "right" : "left")];

    if (
      wrist.visibility < MIN_VISIBILITY ||
      other.visibility >= SWIPE.maxOtherHandVisibility
    ) {
      this.reset();
      return null;
    }

    const prev = this.prev;
    this.prev = { x: wrist.x, t };
    if (!prev) return null;

    const dt = t - prev.t;
    if (dt <= 0 || dt >= 0.5) return null;

    const dx = wrist.x - prev.x;
    const velocity = dx / dt;

    if (velocity * this.sign > SWIPE.minVelocity) {
      if (this.frames === 0) this.onset = t;
      this.frames++;
      this.travelled += Math.abs(dx);
    } else {
      this.reset();
    }

    if (this.frames >= SWIPE.stableFrames && this.travelled >= SWIPE.minDistance) {
      const event = this.fire(t, `${this.hand}_swipe_${this.direction}`, this.onset, {
        hand: this.hand,
        direction: this.direction,
        distance: this.travelled,
        velocity,
      });
      this.reset();
      return event;
    }
    return null;
  }
}

// Swipes are held back briefly and dropped if a clap lands near them,
// since the hands also move sideways when you clap.
export class GestureTracker {
  constructor() {
    this.detectors = [
      new ClapDetector(),
      new SectionDetector("left"),
      new SectionDetector("right"),
      new UpperDetector("left"),
      new UpperDetector("right"),
      new SwipeDetector("left", "left_to_right"),
      new SwipeDetector("right", "right_to_left"),
    ];
    this.pendingSwipes = [];
    this.recentClaps = [];
  }

  update(landmarks, t) {
    const ready = [];

    this.recentClaps = this.recentClaps.filter((c) => t - c <= RESOLVER.clapMemory);

    for (const detector of landmarks ? this.detectors : []) {
      const event = detector.detect(landmarks, t);
      if (!event) continue;

      if (event.name === "clap") this.recentClaps.push(t);

      if (event.name.includes("swipe")) {
        this.pendingSwipes.push({ event, releaseAt: t + RESOLVER.swipeDelay });
      } else {
        ready.push(event);
      }
    }

    while (this.pendingSwipes.length && this.pendingSwipes[0].releaseAt <= t) {
      const { event } = this.pendingSwipes.shift();
      const nearClap = this.recentClaps.some(
        (c) => Math.abs(event.onset - c) < RESOLVER.clapWindow
      );
      if (!nearClap) ready.push(event);
    }

    return ready;
  }
}
