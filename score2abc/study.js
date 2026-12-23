"use strict";

// Offline study renders. Use the same event clock as the desk. There is no
// inferred harmony, dance pattern, humanization or work-specific timing here.
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const playback = require("./review_playback.js");
const [, , folder, renderer] = process.argv;
const abc = fs.readFileSync(path.join(folder, "score.abc"), "utf8");
const events = JSON.parse(fs.readFileSync(path.join(folder, "events.json")));
const write = (name, data) => fs.writeFileSync(path.join(folder, name), data, {flag: "wx"});
const context = vm.createContext({});
vm.runInContext(fs.readFileSync(path.join(renderer, "abc2svg-1.js"), "utf8"), context);
const systems = [];
const parser = playback.withOverlayKeys(new context.abc2svg.Abc({
  img_out: svg => {
    if (svg.includes("<svg")) systems.push(svg);
  },
  read_file: () => { throw new Error("Includes are disabled"); },
  errbld: (severity, message) => { if (severity !== "warn") throw new Error(message); }
}));
parser.tosvg("layout", "%%fullsvg study\n%%partsbox true\n%%measurenb 0\n%%contbarnb true\n%%pagewidth 900px\n");
// Never insert characters into the ABC. Playback indexes refer to this exact text.
parser.tosvg("study", abc);
if (!systems.length) throw new Error("Empty engraving");
systems.forEach((svg, i) => write(`system-${i+1}.svg`, svg));

const rate = 24000;
if (!(events.dur > 0 && events.dur <= 1800)) throw new Error("Expected 0–30 minutes of study audio");
const line = new Float32Array(Math.ceil((events.dur + .1) * rate));
function tone(samples, pitch, start, duration, strength) {
  const freq = 440 * 2 ** ((pitch - 69) / 12);
  const offset = Math.round(start * rate);
  const length = Math.min(samples.length - offset, Math.round((duration + .08) * rate));
  if (!(offset >= 0 && length > 0 && freq > 0 && Number.isFinite(strength))) {
    throw new Error("Invalid tone");
  }
  for (let j = 0; j < length; j++) {
    const t = j / rate, phase = 2 * Math.PI * t * freq;
    const shape = Math.min(t / .005, 1) ** 2 * Math.exp(-Math.max(0,t-duration) * 80);
    let sum = 0;
    for (let k = 1; k <= 5 && freq*k < rate/2; k++) {
      sum += Math.sin(k*phase) * Math.exp(-(.56 + .34*k)*t) / (k*k);
    }
    samples[offset+j] += strength * shape * sum;
  }
}
for (const n of events.melody) tone(line, n.midi, n.time, n.duration, n.volume);
const mix = line.slice();
for (const chord of events.chords) {
  chord.pitches.forEach((pitch, i) => tone(mix, pitch, chord.start, chord.duration, i ? .245 : .33));
}
let peak = 0;
for (let i = 0; i < line.length; i++) peak = Math.max(peak, Math.abs(line[i]), Math.abs(mix[i]));
if (!(peak > 0 && Number.isFinite(peak))) throw new Error("Invalid or silent audio");
function wav(name, samples) {
  const buf = Buffer.alloc(44 + 2*samples.length);
  buf.write("RIFF"); buf.writeUInt32LE(buf.length-8, 4); buf.write("WAVEfmt ", 8);
  buf.writeUInt32LE(16, 16); buf.writeUInt16LE(1, 20); buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(rate, 24); buf.writeUInt32LE(2*rate, 28);
  buf.writeUInt16LE(2, 32); buf.writeUInt16LE(16, 34);
  buf.write("data", 36); buf.writeUInt32LE(buf.length-44, 40);
  for (let j = 0; j < samples.length; j++) {
    buf.writeInt16LE(Math.round(samples[j] * 28670 / peak), 44 + j*2);
  }
  write(name, buf);
}
wav("melody.wav", line);
wav("with-chords.wav", mix);
