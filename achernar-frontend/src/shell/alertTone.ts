let audio: AudioContext | undefined;

export function alertToneSupported(): boolean {
  return typeof AudioContext !== "undefined";
}

function playTone(context: AudioContext): void {
  const tone = context.createOscillator();
  const gain = context.createGain();
  const start = context.currentTime;
  tone.frequency.value = 660;
  gain.gain.setValueAtTime(0, start);
  gain.gain.linearRampToValueAtTime(0.1, start + 0.02);
  gain.gain.linearRampToValueAtTime(0, start + 0.35);
  tone.connect(gain).connect(context.destination);
  tone.addEventListener("ended", () => {
    tone.disconnect();
    gain.disconnect();
  }, { once: true });
  tone.start(start);
  tone.stop(start + 0.36);
}

export async function testCriticalTone(): Promise<void> {
  audio ??= new AudioContext();
  await audio.resume();
  playTone(audio);
}

export function soundCriticalTone(): void {
  if (audio?.state === "running") playTone(audio);
}

export function criticalToneArmed(): boolean {
  return audio?.state === "running";
}

export async function muteCriticalTone(): Promise<void> {
  await audio?.suspend();
}
