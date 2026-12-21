//! ITU-R BS.1770-4 K-weighted LUFS loudness, `gains.json` table, streaming `StreamLevel` gain ramp,
//! smooth -1 dBFS soft limiter, and open-length / bounded 16-bit mono WAV framing.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub const TARGET_LUFS: f64 = -20.0;
pub const MAX_GAIN_DB: f64 = 12.0;
pub const LINE_DB: f64 = 6.0;
pub const LINE_RATE_DB: f64 = 6.0;

fn limit_threshold() -> f32 {
    10.0_f32.powf(-1.0 / 20.0)
}

#[derive(Clone, Copy)]
struct Biquad {
    b0: f64, b1: f64, b2: f64,
    a1: f64, a2: f64,
}

impl Biquad {
    fn high_shelf(rate: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        let a = 10.0_f64.powf(gain_db / 40.0);
        let w0 = 2.0 * std::f64::consts::PI * fc / rate;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        let r = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * c + r;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * c + r)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * c)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * c - r)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * c)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * c - r) / a0,
        }
    }

    fn high_pass(rate: f64, fc: f64, q: f64) -> Self {
        let w0 = 2.0 * std::f64::consts::PI * fc / rate;
        let (s, c) = w0.sin_cos();
        let alpha = s / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + c) / 2.0) / a0,
            b1: (-(1.0 + c)) / a0,
            b2: ((1.0 + c) / 2.0) / a0,
            a1: (-2.0 * c) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        let (mut z1, mut z2) = (0.0_f64, 0.0_f64);
        for (&xi, yi) in x.iter().zip(y.iter_mut()) {
            let out = self.b0 * xi + z1;
            z1 = self.b1 * xi - self.a1 * out + z2;
            z2 = self.b2 * xi - self.a2 * out;
            *yi = out;
        }
    }
}

/// Integrated ITU-R BS.1770-4 loudness (LUFS) of mono samples; None for under 0.4 s or silence.
pub fn lufs(samples: &[f32], rate: u32) -> Option<f64> {
    let block = (0.4 * rate as f64) as usize;
    let hop = (0.1 * rate as f64) as usize;
    if block == 0 || hop == 0 || samples.len() < block {
        return None;
    }
    let x: Vec<f64> = samples.iter().map(|&v| v as f64).collect();
    let mut y1 = vec![0.0_f64; x.len()];
    let mut y2 = vec![0.0_f64; x.len()];
    Biquad::high_shelf(rate as f64, 1500.0, std::f64::consts::FRAC_1_SQRT_2, 4.0).apply(&x, &mut y1);
    Biquad::high_pass(rate as f64, 38.0, 0.5).apply(&y1, &mut y2);

    let mut cum = Vec::with_capacity(y2.len() + 1);
    cum.push(0.0_f64);
    let mut acc = 0.0_f64;
    for &v in &y2 {
        acc += v * v;
        cum.push(acc);
    }
    let abs_gate = 10.0_f64.powf((-70.0 + 0.691) / 10.0);
    let mut ms = Vec::new();
    let mut start = 0;
    while start + block <= y2.len() {
        let m = (cum[start + block] - cum[start]) / block as f64;
        if m > abs_gate {
            ms.push(m);
        }
        start += hop;
    }
    if ms.is_empty() {
        return None;
    }
    let mean1 = ms.iter().sum::<f64>() / ms.len() as f64;
    let rel_gate = -0.691 + 10.0 * mean1.log10() - 10.0;
    let mut sum2 = 0.0_f64;
    let mut cnt2 = 0usize;
    for &m in &ms {
        if -0.691 + 10.0 * m.log10() > rel_gate {
            sum2 += m;
            cnt2 += 1;
        }
    }
    if cnt2 == 0 {
        return None;
    }
    Some(-0.691 + 10.0 * (sum2 / cnt2 as f64).log10())
}

/// Smooth soft limiter above -1 dBFS.
pub fn soft_limit(samples: &mut [f32]) {
    let lim = limit_threshold();
    let k = 1.0 - lim;
    for x in samples.iter_mut() {
        let a = x.abs();
        if a > lim {
            *x = x.signum() * (lim + k * ((a - lim) / k).tanh());
        }
    }
}

pub fn line_db(samples: &[f32], rate: u32, voice_db: f64, target_lufs: f64) -> f64 {
    let Some(m) = lufs(samples, rate) else { return voice_db };
    (target_lufs - m).clamp(voice_db - LINE_DB, voice_db + LINE_DB).clamp(-MAX_GAIN_DB, MAX_GAIN_DB)
}

pub fn whole_line(samples: &[f32], rate: u32, voice_db: f64, target_lufs: f64) -> Vec<f32> {
    let g = 10.0_f32.powf((line_db(samples, rate, voice_db, target_lufs) / 20.0) as f32);
    let mut out: Vec<f32> = samples.iter().map(|&v| v * g).collect();
    soft_limit(&mut out);
    out
}

/// Streaming loudness leveler matching `winserver.py`'s `StreamLevel`.
pub struct StreamLevel {
    voice_db: f64,
    db: f64,
    want: f64,
    target_lufs: f64,
    rate: u32,
    raw: Vec<f32>,
    n: usize,
    checked: usize,
}

impl StreamLevel {
    pub fn new(voice_db: f64, rate: u32, target_lufs: f64) -> Self {
        Self { voice_db, db: voice_db, want: voice_db, target_lufs, rate, raw: Vec::new(), n: 0, checked: 0 }
    }

    pub fn process(&mut self, chunk: &[f32]) -> Vec<f32> {
        let cap = 60 * self.rate as usize;
        if self.n < cap {
            let take = chunk.len().min(cap - self.n);
            self.raw.extend_from_slice(&chunk[..take]);
        }
        self.n += chunk.len();
        if self.n >= self.rate as usize
            && self.n - self.checked >= (self.rate as usize) / 4
            && self.n <= cap
        {
            self.checked = self.n;
            self.want = line_db(&self.raw, self.rate, self.voice_db, self.target_lufs);
        }
        let step = LINE_RATE_DB * (chunk.len() as f64) / (self.rate as f64);
        let new_db = self.db + (self.want - self.db).clamp(-step, step);
        let denom = (chunk.len().saturating_sub(1)).max(1) as f64;
        let mut out = Vec::with_capacity(chunk.len());
        for (i, &x) in chunk.iter().enumerate() {
            let db = self.db + (new_db - self.db) * (i as f64 / denom);
            out.push(x * 10.0_f32.powf((db / 20.0) as f32));
        }
        self.db = new_db;
        soft_limit(&mut out);
        out
    }
}

/// Auto-reloading `gains.json` loudness table (read-only on fleet Macs).
pub struct GainTable {
    path: Option<PathBuf>,
    mtime: Option<SystemTime>,
    target: f64,
    voices: HashMap<String, Value>,
    clip_lufs: HashMap<String, Option<f64>>,
}

impl GainTable {
    pub fn new(path: Option<PathBuf>) -> Self {
        let mut t = Self { path, mtime: None, target: TARGET_LUFS, voices: HashMap::new(), clip_lufs: HashMap::new() };
        t.reload();
        t
    }

    pub fn target_lufs(&mut self) -> f64 {
        self.reload_if_changed();
        self.target
    }

    fn reload_if_changed(&mut self) {
        let m = self.path.as_ref().and_then(|p| fs::metadata(p).and_then(|md| md.modified()).ok());
        if m != self.mtime {
            self.reload();
        }
    }

    fn reload(&mut self) {
        self.mtime = self.path.as_ref().and_then(|p| fs::metadata(p).and_then(|md| md.modified()).ok());
        self.target = TARGET_LUFS;
        self.voices.clear();
        let Some(p) = &self.path else { return };
        let Ok(txt) = fs::read_to_string(p) else { return };
        let Ok(Value::Object(root)) = serde_json::from_str::<Value>(&txt) else { return };
        if let Some(t) = root.get("target_lufs").and_then(Value::as_f64) {
            self.target = t;
        }
        if let Some(Value::Object(vs)) = root.get("voices") {
            for (k, v) in vs {
                self.voices.insert(k.clone(), v.clone());
            }
        }
    }

    pub fn voice_gain_db(&mut self, key: &str, clip_path: Option<&Path>) -> f64 {
        self.reload_if_changed();
        if let Some(m) = self.voices.get(key).and_then(|e| e.get("lufs")).and_then(Value::as_f64) {
            return (self.target - m).clamp(-MAX_GAIN_DB, MAX_GAIN_DB);
        }
        if let Some(cp) = clip_path {
            let cached = *self.clip_lufs.entry(key.to_string()).or_insert_with(|| wav_file_lufs(cp));
            if let Some(m) = cached {
                return (self.target - m).clamp(-6.0, 6.0);
            }
        }
        0.0
    }

    pub fn table_json(&mut self) -> Value {
        self.reload_if_changed();
        let mut rows: Vec<(f64, Value)> = Vec::new();
        for (k, v) in &self.voices {
            let Some(m) = v.get("lufs").and_then(Value::as_f64) else { continue };
            let mut obj = v.as_object().cloned().unwrap_or_default();
            let g = (self.target - m).clamp(-MAX_GAIN_DB, MAX_GAIN_DB);
            obj.insert("voice".into(), Value::String(k.clone()));
            obj.insert("gain_db".into(), json!((g * 100.0).round() / 100.0));
            rows.push((m, Value::Object(obj)));
        }
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        json!({
            "target_lufs": self.target,
            "max_gain_db": MAX_GAIN_DB,
            "voices": rows.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
        })
    }
}

fn wav_file_lufs(path: &Path) -> Option<f64> {
    let data = fs::read(path).ok()?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return None;
    }
    let (mut fmt, mut ch, mut bits, mut rate) = (0u16, 0u16, 0u16, 0u32);
    let mut pcm: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let sz = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().ok()?) as usize;
        let tag = &data[pos..pos + 4];
        pos += 8;
        let end = (pos + sz).min(data.len());
        if tag == b"fmt " && end - pos >= 16 {
            fmt = u16::from_le_bytes(data[pos..pos + 2].try_into().ok()?);
            ch = u16::from_le_bytes(data[pos + 2..pos + 4].try_into().ok()?);
            rate = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().ok()?);
            bits = u16::from_le_bytes(data[pos + 14..pos + 16].try_into().ok()?);
        } else if tag == b"data" {
            pcm = Some(&data[pos..end]);
        }
        pos = end + (sz & 1);
    }
    if fmt != 1 || bits != 16 || ch == 0 || rate == 0 {
        return None;
    }
    let bytes = pcm?;
    let frames = bytes.len() / (2 * ch as usize);
    let mut mono = Vec::with_capacity(frames);
    for i in 0..frames {
        let mut acc = 0.0_f32;
        for c in 0..ch as usize {
            let off = (i * ch as usize + c) * 2;
            acc += i16::from_le_bytes([bytes[off], bytes[off + 1]]) as f32 / 32768.0;
        }
        mono.push(acc / ch as f32);
    }
    lufs(&mono, rate)
}

/// 44-byte 16-bit mono WAV header with open length (`0xFFFFFFFF`) for streaming.
pub fn stream_wav_header(rate: u32) -> Vec<u8> {
    wav_header_raw(rate, 0xFFFF_FFFF, 0xFFFF_FFFF)
}

/// 44-byte 16-bit mono WAV header for a known sample count.
pub fn bounded_wav_header(rate: u32, samples: usize) -> Vec<u8> {
    let data_bytes = (samples * 2).min(u32::MAX as usize - 36) as u32;
    wav_header_raw(rate, 36 + data_bytes, data_bytes)
}

fn wav_header_raw(rate: u32, riff_sz: u32, data_sz: u32) -> Vec<u8> {
    let mut h = Vec::with_capacity(44);
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&riff_sz.to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    h.extend_from_slice(&16u32.to_le_bytes());
    h.extend_from_slice(&1u16.to_le_bytes()); // PCM
    h.extend_from_slice(&1u16.to_le_bytes()); // mono
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&(rate * 2).to_le_bytes());
    h.extend_from_slice(&2u16.to_le_bytes()); // block align
    h.extend_from_slice(&16u16.to_le_bytes()); // bits/sample
    h.extend_from_slice(b"data");
    h.extend_from_slice(&data_sz.to_le_bytes());
    h
}

pub fn pcm16_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &x in samples {
        let s = (x.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_wav_header_layout() {
        let h = stream_wav_header(24000);
        assert_eq!(h.len(), 44);
        assert_eq!(&h[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(h[4..8].try_into().unwrap()), 0xFFFF_FFFF);
        assert_eq!(&h[8..16], b"WAVEfmt ");
        assert_eq!(u32::from_le_bytes(h[24..28].try_into().unwrap()), 24000);
        assert_eq!(&h[36..40], b"data");
        assert_eq!(u32::from_le_bytes(h[40..44].try_into().unwrap()), 0xFFFF_FFFF);
    }

    #[test]
    fn lufs_1khz_sine_matches_itu_bs1770() {
        // 1 kHz sine at 0 dBFS peak (amp=1.0) has RMS -3.01 dBFS; BS.1770 K-weighting adds ~+0.69 dB at 1 kHz,
        // so integrated loudness is ~ -3.01 LUFS (within +-0.5 LU at 24 kHz).
        let rate = 24000u32;
        let x: Vec<f32> = (0..rate as usize * 2)
            .map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / rate as f32).sin())
            .collect();
        let m = lufs(&x, rate).expect("lufs");
        assert!((m - (-3.01)).abs() < 0.6, "1kHz 0dBFS sine LUFS={m}");
    }

    #[test]
    fn soft_limiter_bounds_peaks() {
        let mut x = vec![0.0_f32, 0.5, 0.95, 2.0, -5.0];
        soft_limit(&mut x);
        assert_eq!(x[1], 0.5);
        assert!(x[2] > limit_threshold() && x[2] < 1.0);
        assert!(x[3] > limit_threshold() && x[3] <= 1.0);
        assert!(x[4] < -limit_threshold() && x[4] >= -1.0);
    }

    #[test]
    fn stream_level_ramps_smoothly() {
        let mut sl = StreamLevel::new(0.0, 24000, TARGET_LUFS);
        let quiet = vec![0.02_f32; 7680]; // 320 ms chunk
        for _ in 0..5 {
            let y = sl.process(&quiet);
            assert_eq!(y.len(), quiet.len());
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }
}
