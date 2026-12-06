#!/usr/bin/env node
/**
 * Deterministic zero-dependency stereo procedural score & hit-point SFX synthesizer.
 * Outputs 48 kHz 16-bit stereo PCM WAV with zero third-party samples or copyright risk.
 */
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const getArg = (flag, fallback) => {
  const idx = args.indexOf(flag);
  return idx !== -1 && idx + 1 < args.length ? args[idx + 1] : fallback;
};

const SR = 48000;
const DUR = Math.max(2.0, parseFloat(getArg('--duration', '16.0')));
const BPM = Math.max(40.0, parseFloat(getArg('--bpm', '120.0')));
const PRESET = getArg('--preset', 'cinematic');
const OUT = getArg('--out', './output/procedural_score.wav');
let seed = parseInt(getArg('--seed', '20261206'), 10) >>> 0;

const N = Math.floor(SR * DUR);
const L = new Float64Array(N);
const R = new Float64Array(N);

function rand() {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return (seed / 4294967296) * 2 - 1;
}

const midiToHz = (m) => 440 * Math.pow(2, (m - 69) / 12);

function addSample(idx, val, pan = 0) {
  if (idx < 0 || idx >= N) return;
  const angle = (pan + 1) * 0.25 * Math.PI;
  L[idx] += val * Math.cos(angle);
  R[idx] += val * Math.sin(angle);
}

function lowpassInPlace(buf, cutoffHz) {
  const rc = 1 / (2 * Math.PI * cutoffHz);
  const dt = 1 / SR;
  const alpha = dt / (rc + dt);
  let y = 0;
  for (let i = 0; i < buf.length; i++) {
    y += alpha * (buf[i] - y);
    buf[i] = y;
  }
}

function addWarmPad(t0, dur, notesMidi, amp, attack = 1.0, release = 1.4) {
  const start = Math.floor(t0 * SR);
  const len = Math.floor(dur * SR);
  const freqs = notesMidi.map(midiToHz);
  for (let i = 0; i < len && start + i < N; i++) {
    const t = i / SR;
    let env = 1;
    if (t < attack) env = Math.sin((t / attack) * Math.PI * 0.5);
    else if (t > dur - release) env = Math.sin(Math.max(0, (dur - t) / release) * Math.PI * 0.5);
    let sL = 0, sR = 0;
    for (let k = 0; k < freqs.length; k++) {
      const f = freqs[k];
      const drift = 1 + 0.002 * Math.sin(2 * Math.PI * (0.17 + k * 0.06) * t);
      const voice = (Math.sin(2 * Math.PI * f * drift * t) + 0.6 * Math.sin(2 * Math.PI * (f * 1.003) * t + k) + 0.14 * Math.sin(4 * Math.PI * f * t)) / (freqs.length * 1.5);
      const pan = freqs.length > 1 ? ((k / (freqs.length - 1)) * 2 - 1) * 0.6 : 0;
      const angle = (pan + 1) * 0.25 * Math.PI;
      sL += voice * Math.cos(angle);
      sR += voice * Math.sin(angle);
    }
    L[start + i] += sL * env * amp;
    R[start + i] += sR * env * amp;
  }
}

function addBowl(t0, freq, dur, amp, pan = 0) {
  const start = Math.floor(t0 * SR);
  const len = Math.floor(dur * SR);
  const partials = [[1.0, 1.0, 0.35], [2.756, 0.40, 0.65], [5.404, 0.13, 1.15]];
  for (let i = 0; i < len && start + i < N; i++) {
    const t = i / SR;
    const attack = Math.min(1, t / 0.018);
    let s = 0;
    for (const [ratio, gain, decay] of partials) {
      s += Math.sin(2 * Math.PI * freq * ratio * t) * gain * Math.exp(-t * decay);
    }
    addSample(start + i, s * attack * amp, pan);
  }
}

function addPluck(t0, midi, dur, amp, pan = 0) {
  const start = Math.floor(t0 * SR);
  const len = Math.floor(dur * SR);
  const f0 = midiToHz(midi);
  let phase = 0;
  for (let i = 0; i < len && start + i < N; i++) {
    const t = i / SR;
    phase += (2 * Math.PI * f0) / SR;
    const env = Math.min(1, t / 0.004) * Math.exp(-t * 3.4);
    const s = Math.sin(phase) + 0.25 * Math.sin(phase * 2) * Math.exp(-t * 7);
    addSample(start + i, s * env * amp, pan);
  }
}

function addSubHit(t0, startHz, endHz, dur, amp) {
  const start = Math.floor(t0 * SR);
  const len = Math.floor(dur * SR);
  let phase = 0;
  for (let i = 0; i < len && start + i < N; i++) {
    const t = i / SR;
    const f = endHz + (startHz - endHz) * Math.exp(-t * 14);
    phase += (2 * Math.PI * f) / SR;
    const env = Math.min(1, t / 0.008) * Math.exp(-t * (2.6 / Math.max(0.3, dur)));
    addSample(start + i, Math.sin(phase) * env * amp, 0);
  }
}

function addSwell(t0, dur, amp) {
  const start = Math.floor(t0 * SR);
  const len = Math.floor(dur * SR);
  const buf = new Float64Array(len);
  for (let i = 0; i < len; i++) buf[i] = rand();
  lowpassInPlace(buf, 780);
  for (let i = 0; i < len && start + i < N; i++) {
    const u = i / len;
    const env = Math.sin(u * Math.PI);
    addSample(start + i, buf[i] * env * amp, -0.4 + 0.8 * u);
  }
}

// Arrange score on the exact BPM bar grid
const beatSec = 60.0 / BPM;
const barSec = beatSec * 4.0;
const progressions = [
  [50, 57, 62, 66], // Dmaj
  [43, 50, 55, 62], // Gmaj7
  [47, 54, 59, 64], // Bm7
  [45, 52, 57, 64], // Asus4
];
const arpNotes = [62, 66, 69, 71, 74, 71, 69, 66];

for (let bar = 0; bar * barSec < DUR; bar++) {
  const tBar = bar * barSec;
  const durBar = Math.min(barSec + 0.6, DUR - tBar);
  const chord = progressions[bar % progressions.length];
  addWarmPad(tBar, durBar, chord, 0.28, 0.6, 1.0);

  if (PRESET === 'cinematic') {
    addSubHit(tBar, 90, 44, 1.2, 0.24);
    if (bar % 2 === 0) addBowl(tBar, midiToHz(50), 3.6, 0.26, 0.0);
    if (tBar + barSec - 0.8 > 0 && tBar + barSec < DUR) addSwell(tBar + barSec - 0.8, 0.9, 0.14);
    for (let step = 0; step < 8; step++) {
      const tStep = tBar + step * (beatSec * 0.5);
      if (tStep < DUR - 0.2) {
        addPluck(tStep, arpNotes[step % arpNotes.length], 0.9, 0.15, ((step % 4) - 1.5) * 0.25);
      }
    }
  } else {
    if (bar % 2 === 0) addBowl(tBar + 0.2, midiToHz(50), 4.5, 0.22, -0.15);
  }
}

// Master gentle fade-out and -1.2 dBFS peak normalization
const fadeOutSamples = Math.min(Math.floor(1.5 * SR), Math.floor(N * 0.2));
for (let i = 0; i < fadeOutSamples; i++) {
  const g = 0.5 * (1 + Math.cos(Math.PI * (i / fadeOutSamples)));
  const idx = N - fadeOutSamples + i;
  L[idx] *= g;
  R[idx] *= g;
}

let peak = 1e-9;
for (let i = 0; i < N; i++) {
  peak = Math.max(peak, Math.abs(L[i]), Math.abs(R[i]));
}
const norm = Math.min(1.0, 0.87 / peak);

const pcmBytes = Buffer.alloc(44 + N * 4);
pcmBytes.write('RIFF', 0);
pcmBytes.writeUInt32LE(36 + N * 4, 4);
pcmBytes.write('WAVEfmt ', 8);
pcmBytes.writeUInt32LE(16, 16);
pcmBytes.writeUInt16LE(1, 20);
pcmBytes.writeUInt16LE(2, 22);
pcmBytes.writeUInt32LE(SR, 24);
pcmBytes.writeUInt32LE(SR * 4, 28);
pcmBytes.writeUInt16LE(4, 32);
pcmBytes.writeUInt16LE(16, 34);
pcmBytes.write('data', 36);
pcmBytes.writeUInt32LE(N * 4, 40);

for (let i = 0; i < N; i++) {
  const sL = Math.max(-1, Math.min(1, L[i] * norm));
  const sR = Math.max(-1, Math.min(1, R[i] * norm));
  pcmBytes.writeInt16LE(Math.round(sL * 32767), 44 + i * 4);
  pcmBytes.writeInt16LE(Math.round(sR * 32767), 44 + i * 4 + 2);
}

fs.mkdirSync(path.dirname(path.resolve(OUT)), { recursive: true });
fs.writeFileSync(OUT, pcmBytes);
console.log(JSON.stringify({ state: 'completed', path: path.resolve(OUT), duration_sec: DUR, bpm: BPM, sample_rate: SR }));
