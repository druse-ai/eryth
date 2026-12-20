//! Images in chat requests: data: URLs -> decoded, resized 8-bit RGB for the engine (docs/vision.md).
//!
//! An image file comes from whoever sends the request, so it is never decoded in the server process: a helper process
//! (this binary, `server --image-helper`) reads the file from stdin, checks its size before it decodes it, and writes
//! the resized pixels to stdout. It has no access to files or the network (macOS sandbox), a decoder memory limit, a
//! CPU limit and a deadline. Nothing here fetches anything: only data: URLs are accepted.
//!
//! The resize is the one of the model's reference preprocessing in transformers (Prep: the size rule, then torch's
//! antialiased bicubic or Lanczos on 8-bit pixels), bit for bit (server/tests/test_vision.py).

use base64::Engine as _;
use serde_json::{json, Map, Value};
use std::ffi::{c_char, c_int, CStr};
use std::io::{Cursor, Read, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::{Duration, Instant};

/// encoded bytes of one image file
pub const MAX_FILE: usize = 32 << 20;
/// pixels of one image file as it is (before the resize), and its longer side
const MAX_SOURCE_PIXELS: u64 = 64 << 20;
const MAX_SOURCE_SIDE: u32 = 32768;
/// what the decoder may allocate
const MAX_DECODE_ALLOC: u64 = 1 << 30;
/// images in one request, and their pixels together after the resize
pub const MAX_IMAGES: usize = 64;
const MAX_REQUEST_PIXELS: u64 = 64 << 20;
/// default --image-max-pixels: 4096 tokens; the model itself goes to 16777216
pub const DEFAULT_MAX_PIXELS: u64 = 4 << 20;
/// what --image-min-pixels and --image-max-pixels accept
pub const PIXELS: std::ops::RangeInclusive<u64> = 65536..=16777216;
/// seconds a helper process may take, of CPU time and of wall time
const HELPER_CPU_S: u64 = 20;
const HELPER_WALL: Duration = Duration::from_secs(30);
/// resized images kept for the next request of the same conversation
const CACHE_BYTES: usize = 64 << 20;

/// The reference preprocessing a model family uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prep {
    /// Qwen2VLImageProcessor: a pixel count in [min, max], bicubic
    Qwen,
    /// MuseGlimmerImageProcessor: the grid of at most max / factor^2 tokens nearest to the aspect ratio, Lanczos
    Glimmer,
}

impl Prep {
    const ALL: [(&str, Prep); 2] = [("qwen", Prep::Qwen), ("glimmer", Prep::Glimmer)];
    fn name(self) -> &'static str {
        Self::ALL.iter().find(|(_, p)| *p == self).unwrap().0
    }
    fn named(s: &str) -> Option<Prep> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, p)| *p)
    }
}

/// What the model's files say about its images.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub prep: Prep,
    /// the token that stands for an image in the chat template's text
    pub pad: u32,
    /// the vision tower's patch side times its merge size: one token is factor x factor pixels
    pub factor: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
}

impl Config {
    /// None: the model has no vision tower, or one that needs other preprocessing than this one. `cap`: the largest
    /// resized image (--image-max-pixels). `floor`: Qwen4's images are enlarged to at least that many pixels
    /// (--image-min-pixels; the model's own minimum applies too).
    pub fn load(model: &Path, floor: u64, cap: u64) -> Option<Config> {
        let read = |name: &str| -> Option<Value> {
            serde_json::from_slice(&std::fs::read(model.join(name)).ok()?).ok()
        };
        let c = read("config.json")?;
        if c.get("model_type").and_then(|t| t.as_str()) == Some("muse_glimmer") {
            return Config::glimmer(&c, &read("processor_config.json")?, cap);
        }
        let v = c.get("vision_config")?;
        let n = |o: &Value, k: &str, d: u64| o.get(k).map_or(Some(d), |x| x.as_u64());
        let (patch, merge) = (n(v, "patch_size", 16)?, n(v, "spatial_merge_size", 2)?);
        let pad = c.get("image_token_id")?.as_u64()? as u32;
        let p = read("preprocessor_config.json").unwrap_or(json!({}));
        let half = |k: &str| match p.get(k) {
            None => true,
            Some(a) => a.as_array().is_some_and(|a| a.len() == 3 && a.iter().all(|x| x.as_f64() == Some(0.5))),
        };
        if (patch, merge) != (16, 2)
            || n(&p, "patch_size", 16)? != patch
            || n(&p, "merge_size", 2)? != merge
            || !half("image_mean")
            || !half("image_std")
        {
            return None;
        }
        let size = p.get("size").cloned().unwrap_or(json!({}));
        let min_pixels = n(&size, "shortest_edge", 65536)?.max(floor);
        let max_pixels = n(&size, "longest_edge", 16777216)?.min(cap).max(min_pixels);
        Some(Config { prep: Prep::Qwen, pad, factor: (patch * merge) as u32, min_pixels, max_pixels })
    }

    fn glimmer(c: &Value, p: &Value, cap: u64) -> Option<Config> {
        let (v, p) = (c.get("vision_config")?, p.get("image_processor")?);
        let n = |o: &Value, k: &str| o.get(k).and_then(|x| x.as_u64());
        let half = |k: &str| p.get(k).and_then(|a| a.as_array()).is_some_and(|a| {
            a.len() == 3 && a.iter().all(|x| x.as_f64() == Some(0.5))
        });
        let (patch, merge, tokens) = (n(v, "patch_size")?, n(v, "merge_size")?, n(p, "max_image_tokens")?);
        let lanczos = n(p, "resample") == Some(1); // Pillow's number for it
        if (patch, merge) != (14, 2)
            || (n(p, "patch_size")?, n(p, "merge_size")?) != (patch, merge)
            || !(1..=16384).contains(&tokens)
            || !lanczos
            || !half("image_mean")
            || !half("image_std")
        {
            return None;
        }
        let token = (patch * merge).pow(2);
        Some(Config {
            prep: Prep::Glimmer,
            pad: n(c, "image_token_id")? as u32,
            factor: (patch * merge) as u32,
            min_pixels: token,
            max_pixels: tokens.min(cap / token).max(1) * token,
        })
    }

    /// The rendered chat as the tokenizer gets it: Glimmer's template writes one `<|patch|>` per image, and its
    /// reference processor puts the marks around it.
    pub fn mark(&self, text: String) -> String {
        match self.prep {
            Prep::Qwen => text,
            Prep::Glimmer => text.replace("<|patch|>", "<|image_start|><|patch|><|image_end|>"),
        }
    }
}

/// A resized image: w and h are multiples of Config::factor.
pub struct Image {
    pub w: u32,
    pub h: u32,
    /// w * h * 3 bytes, row by row
    pub rgb: Vec<u8>,
    /// SHA-256 of the size and the pixels: what the prompt cache compares
    pub hash: [u8; 32],
}

impl Image {
    fn new(w: u32, h: u32, rgb: Vec<u8>) -> Image {
        let mut b = Vec::with_capacity(8 + rgb.len());
        b.extend_from_slice(&w.to_le_bytes());
        b.extend_from_slice(&h.to_le_bytes());
        b.extend_from_slice(&rgb);
        let hash = sha256(&b);
        Image { w, h, rgb, hash }
    }
    pub fn tokens(&self, factor: u32) -> usize {
        (self.w / factor) as usize * (self.h / factor) as usize
    }
    fn hex(&self) -> String {
        self.hash.iter().map(|b| format!("{b:02x}")).collect()
    }
}

fn sha256(b: &[u8]) -> [u8; 32] {
    extern "C" {
        fn CC_SHA256(data: *const u8, len: u32, md: *mut u8) -> *mut u8; // CommonCrypto, in libSystem
    }
    let mut out = [0u8; 32];
    assert!(b.len() <= u32::MAX as usize);
    unsafe { CC_SHA256(b.as_ptr(), b.len() as u32, out.as_mut_ptr()) };
    out
}

/// Rounding both sides up to whole tokens can take an enlarged image past the minimum (2.8 times at 65536 pixels and
/// aspect ratio 200), and it must still fit the maximum.
pub fn check_limits(min: u64, max: u64) -> Result<(), String> {
    if min > *PIXELS.start() && min > max / 4 {
        return Err(format!("--image-min-pixels {min} must be at most a quarter of --image-max-pixels ({max})"));
    }
    Ok(())
}

// ---- the resize (transformers, torch) ----

/// transformers' smart_resize: both sides multiples of `factor`, the pixel count in [min, max], the aspect ratio kept
/// as well as that allows. -> (w, h)
pub fn smart_resize(w: u32, h: u32, factor: u32, min: u64, max: u64) -> Result<(u32, u32), String> {
    let (wf, hf, f) = (w as f64, h as f64, factor as f64);
    if w == 0 || h == 0 {
        return Err("the image is empty".into());
    }
    if wf.max(hf) / wf.min(hf) > 200.0 {
        return Err(format!("the image is {w}x{h}: its aspect ratio must be at most 200"));
    }
    let mut hb = (hf / f).round_ties_even() * f;
    let mut wb = (wf / f).round_ties_even() * f;
    if hb * wb > max as f64 {
        let beta = (hf * wf / max as f64).sqrt();
        hb = f.max((hf / beta / f).floor() * f);
        wb = f.max((wf / beta / f).floor() * f);
    } else if hb * wb < min as f64 {
        let beta = (min as f64 / (hf * wf)).sqrt();
        hb = (hf * beta / f).ceil() * f;
        wb = (wf * beta / f).ceil() * f;
    }
    Ok((wb as u32, hb as u32))
}

/// MuseGlimmerImageProcessor's smart_resize: of the token grids around the image's own size (shrunk to `max` pixels if
/// it has more), the one nearest to its aspect ratio. Of two that are as near (a square image has them often) the larger
/// one, as llama.cpp does; transformers takes whichever its hash set yields first. -> (w, h)
pub fn grid_resize(w: u32, h: u32, factor: u32, max: u64) -> Result<(u32, u32), String> {
    let (wf, hf, f) = (w as f64, h as f64, factor as f64);
    if w == 0 || h == 0 {
        return Err("the image is empty".into());
    }
    if wf.max(hf) / wf.min(hf) > 200.0 {
        return Err(format!("the image is {w}x{h}: its aspect ratio must be at most 200"));
    }
    let tokens = (max / (factor as u64).pow(2)) as f64;
    let (mut gh, mut gw) = (hf / f, wf / f);
    let ratio = gw / gh;
    if gh * gw > tokens {
        gh = (tokens / ratio).sqrt();
        gw = gh * ratio;
    }
    let mut best: Option<(f64, f64, f64)> = None; // distance, rows, columns
    for r in [gh.floor(), gh.ceil()] {
        for c in [gw.floor(), gw.ceil()] {
            if r < 1.0 || c < 1.0 || r * c > tokens {
                continue;
            }
            let d = (r / c - hf / wf).abs();
            if best.is_none_or(|(bd, br, bc)| d < bd || (d == bd && r * c > br * bc)) {
                best = Some((d, r, c));
            }
        }
    }
    let (r, c) = match best {
        Some((_, r, c)) => (r, c),
        None => (gh.round_ties_even().max(1.0), gw.round_ties_even().max(1.0)),
    };
    Ok((c as u32 * factor, r as u32 * factor))
}

/// A resize filter and its radius, as torch (and Pillow) have them.
type Filter = (fn(f64) -> f64, f64);
const BICUBIC: Filter = (bicubic, 2.0);
const LANCZOS: Filter = (lanczos, 3.0);

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn lanczos(x: f64) -> f64 {
    let sinc = |x: f64| {
        let x = x * std::f64::consts::PI;
        if x == 0.0 { 1.0 } else { x.sin() / x }
    };
    if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

/// One axis of torch's antialiased resize of 8-bit pixels: for every output position the first input position and the
/// 16-bit fixed-point weights, and their precision in bits.
fn axis_weights(input: usize, output: usize, (filter, radius): Filter) -> (Vec<(usize, Vec<i32>)>, u32) {
    let scale = input as f64 / output as f64;
    let support = if scale >= 1.0 { radius * scale } else { radius };
    let inv = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let max_taps = support.ceil() as usize * 2 + 1;
    let mut wt_max = 0f64;
    let rows: Vec<(usize, Vec<f64>)> = (0..output)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as i64).max(0);
            let n = (((center + support + 0.5) as i64).min(input as i64) - lo).clamp(0, max_taps as i64);
            let mut w: Vec<f64> = (0..n).map(|j| filter(((j + lo) as f64 - center + 0.5) * inv)).collect();
            let total: f64 = w.iter().sum();
            if total != 0.0 {
                w.iter_mut().for_each(|x| *x /= total);
            }
            wt_max = w.iter().fold(wt_max, |a, &b| a.max(b));
            (lo as usize, w)
        })
        .collect();
    let mut precision = 0u32;
    while precision < 22 && ((0.5 + wt_max * (1i64 << (precision + 1)) as f64) as i32) < (1 << 15) {
        precision += 1;
    }
    let one = (1i64 << precision) as f64;
    let fixed = |x: f64| (x * one + if x < 0.0 { -0.5 } else { 0.5 }) as i32;
    (rows.into_iter().map(|(lo, w)| (lo, w.into_iter().map(fixed).collect())).collect(), precision)
}

/// torch.nn.functional.interpolate(antialias=True) of an 8-bit RGB image with a filter: width first, then height,
/// rounded to 8 bits after each; an axis that keeps its size is left alone.
fn resize(src: Vec<u8>, w: usize, h: usize, nw: usize, nh: usize, filter: Filter) -> Vec<u8> {
    let px = |acc: i32, p: u32| (acc >> p).clamp(0, 255) as u8;
    let mut cur = src;
    if nw != w {
        let (t, p) = axis_weights(w, nw, filter);
        let mut out = vec![0u8; nw * h * 3];
        for (row, o) in cur.chunks_exact(w * 3).zip(out.chunks_exact_mut(nw * 3)) {
            for ((lo, wt), d) in t.iter().zip(o.chunks_exact_mut(3)) {
                let mut a = [1i32 << (p - 1); 3];
                for (s, &k) in row[lo * 3..].chunks_exact(3).zip(wt) {
                    for c in 0..3 {
                        a[c] += s[c] as i32 * k;
                    }
                }
                for c in 0..3 {
                    d[c] = px(a[c], p);
                }
            }
        }
        cur = out;
    }
    if nh != h {
        let (t, p) = axis_weights(h, nh, filter);
        let stride = nw * 3;
        let mut out = vec![0u8; stride * nh];
        let mut acc = vec![0i32; stride];
        for ((lo, wt), o) in t.iter().zip(out.chunks_exact_mut(stride)) {
            acc.fill(1 << (p - 1));
            for (j, &k) in wt.iter().enumerate() {
                let s = &cur[(lo + j) * stride..(lo + j + 1) * stride];
                acc.iter_mut().zip(s).for_each(|(a, &x)| *a += x as i32 * k);
            }
            o.iter_mut().zip(&acc).for_each(|(d, &a)| *d = px(a, p));
        }
        cur = out;
    }
    cur
}

// ---- decoding (in the helper process only) ----

/// An image file -> 8-bit RGB, upright (EXIF orientation applied), transparency on white. The size is checked before
/// any pixel is decoded.
fn decode(file: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    use image::{ImageDecoder, ImageFormat};
    let format = image::guess_format(file).ok();
    if !matches!(format, Some(ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP | ImageFormat::Gif)) {
        return Err("not a PNG, JPEG, WebP or GIF image".into());
    }
    let bad = |e: image::ImageError| format!("cannot decode the image: {e}");
    let mut reader = image::ImageReader::with_format(Cursor::new(file), format.unwrap());
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_SIDE);
    limits.max_image_height = Some(MAX_SOURCE_SIDE);
    limits.max_alloc = Some(MAX_DECODE_ALLOC);
    reader.limits(limits);
    let mut dec = reader.into_decoder().map_err(bad)?;
    let (w, h) = dec.dimensions();
    if w as u64 * h as u64 > MAX_SOURCE_PIXELS {
        return Err(format!("the image is {w}x{h}: at most {MAX_SOURCE_PIXELS} pixels"));
    }
    let orientation = dec.orientation().map_err(bad)?;
    let mut img = image::DynamicImage::from_decoder(dec).map_err(bad)?;
    img.apply_orientation(orientation);
    let (w, h) = (img.width(), img.height());
    if !img.color().has_alpha() {
        return Ok((w, h, img.into_rgb8().into_raw()));
    }
    let rgba = img.into_rgba8().into_raw();
    let mut rgb = Vec::with_capacity(rgba.len() / 4 * 3);
    for p in rgba.chunks_exact(4) {
        for c in 0..3 {
            // Pillow's paste with a mask: in * a + 255 * (255 - a), divided by 255 with rounding
            let t = p[c] as u32 * p[3] as u32 + 255 * (255 - p[3] as u32) + 128;
            rgb.push((((t >> 8) + t) >> 8) as u8);
        }
    }
    Ok((w, h, rgb))
}

fn process(file: &[u8], prep: Prep, factor: u32, min: u64, max: u64) -> Result<(u32, u32, Vec<u8>), String> {
    let (w, h, rgb) = decode(file)?;
    let ((nw, nh), filter) = match prep {
        Prep::Qwen => (smart_resize(w, h, factor, min, max)?, BICUBIC),
        Prep::Glimmer => (grid_resize(w, h, factor, max)?, LANCZOS),
    };
    Ok((nw, nh, resize(rgb, w as usize, h as usize, nw as usize, nh as usize, filter)))
}

/// `server --image-helper PREP FACTOR MIN MAX`: one image file on stdin; on stdout its resized width and height (32-bit
/// little-endian) and pixels, or on stderr why not (exit code 1).
pub fn helper_main(args: &[String]) -> i32 {
    unsafe {
        let cpu = libc::rlimit { rlim_cur: HELPER_CPU_S, rlim_max: HELPER_CPU_S };
        libc::setrlimit(libc::RLIMIT_CPU, &cpu);
        let none = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        libc::setrlimit(libc::RLIMIT_CORE, &none);
    }
    if !sandbox() {
        eprintln!("the image helper could not enter its sandbox");
        return 1;
    }
    let prep = args.first().and_then(|a| Prep::named(a));
    let n: Vec<u64> = args.iter().skip(1).filter_map(|a| a.parse().ok()).collect();
    let mut file = vec![];
    let r = match (prep.zip(Some(n.as_slice())), std::io::stdin().lock().take(MAX_FILE as u64 + 1).read_to_end(&mut file)) {
        (_, Ok(len)) if len > MAX_FILE => Err(format!("the image file is larger than {MAX_FILE} bytes")),
        (Some((prep, &[factor, min, max])), Ok(_)) => process(&file, prep, factor as u32, min, max),
        _ => Err("image helper: bad arguments or input".into()),
    };
    match r {
        Ok((w, h, rgb)) => {
            let mut out = std::io::stdout().lock();
            let head = [w.to_le_bytes(), h.to_le_bytes()].concat();
            (out.write_all(&head).is_err() || out.write_all(&rgb).is_err() || out.flush().is_err()) as i32
        }
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

/// From here on this process can compute and use the files it has open, nothing else.
fn sandbox() -> bool {
    extern "C" {
        fn sandbox_init(profile: *const c_char, flags: u64, err: *mut *mut c_char) -> c_int;
    }
    let mut err: *mut c_char = std::ptr::null_mut();
    // not the named "pure-computation" profile: macOS 27 kills a process that enters it
    unsafe { sandbox_init(c"(version 1)(deny default)".as_ptr(), 0, &mut err) == 0 }
}

// ---- the server's side ----

/// another program as the helper (server --test-hooks with ERYTH_TEST_IMAGE_HELPER)
pub static TEST_HELPER: OnceLock<PathBuf> = OnceLock::new();

/// Decode and resize an image file in a helper process. `gone`: stop early, the client left.
pub fn load(file: Vec<u8>, c: &Config, gone: &dyn Fn() -> bool) -> Result<Image, String> {
    if file.len() > MAX_FILE {
        return Err(format!("the image file is larger than {MAX_FILE} bytes"));
    }
    let exe = match TEST_HELPER.get() {
        Some(p) => p.clone(),
        None => std::env::current_exe().map_err(|e| format!("image helper: {e}"))?,
    };
    let mut child = Command::new(exe)
        .args(["server", "--image-helper", c.prep.name()])
        .args([c.factor as u64, c.min_pixels, c.max_pixels].map(|x| x.to_string()))
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("image helper: {e}"))?;
    let (mut i, o, e) = (child.stdin.take().unwrap(), child.stdout.take().unwrap(), child.stderr.take().unwrap());
    // a helper that dies before it has read its input must cost this request, not this process
    unsafe { libc::fcntl(i.as_raw_fd(), libc::F_SETNOSIGPIPE, 1) };
    let cap = 8 + c.max_pixels * 3;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = i.write_all(&file); // the helper reads all of it before it answers, or exits early
        drop((i, file));
        let (mut out, mut err) = (vec![], vec![]);
        let _ = o.take(cap + 1).read_to_end(&mut out);
        let _ = e.take(2000).read_to_end(&mut err);
        let _ = tx.send((out, err));
    });
    let t0 = Instant::now();
    let got = loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(x) => break Some(x),
            Err(mpsc::RecvTimeoutError::Timeout) if t0.elapsed() < HELPER_WALL && !gone() => {}
            Err(_) => break None,
        }
    };
    let ok = reap(&mut child, got.is_some());
    let Some((mut out, err)) = got else {
        return Err("the image took too long to decode".into());
    };
    if !ok {
        let why = String::from_utf8_lossy(&err).trim().to_string();
        return Err(if why.is_empty() { "cannot decode the image".into() } else { why });
    }
    let side = |b: &[u8], at: usize| b.get(at..at + 4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).unwrap_or(0);
    let (w, h) = (side(&out, 0), side(&out, 4));
    if w == 0 || h == 0 || w % c.factor != 0 || h % c.factor != 0 || out.len() as u64 != 8 + w as u64 * h as u64 * 3 {
        return Err("image helper: bad reply".into());
    }
    out.drain(..8);
    Ok(Image::new(w, h, out))
}

/// The helper's end: whether it exited with 0. One that has not answered is killed.
fn reap(child: &mut Child, answered: bool) -> bool {
    if !answered {
        let _ = child.kill();
    }
    child.wait().map(|s| s.success()).unwrap_or(false)
}

/// A content part's image URL, or None when the part is not an image.
pub fn part_url(p: &Map<String, Value>) -> Option<Result<&str, String>> {
    let t = p.get("type").and_then(|t| t.as_str())?;
    if t != "image_url" && t != "image" {
        return None;
    }
    let u = ["image_url", "image", "url"].iter().find_map(|k| p.get(*k));
    let u = u.and_then(|u| u.as_str().or_else(|| u.get("url").and_then(|u| u.as_str())));
    Some(match u {
        Some(u) if u.get(..5).is_some_and(|s| s.eq_ignore_ascii_case("data:")) => Ok(u),
        Some(_) => Err(format!("{t}: only data: URLs are accepted (this server does not fetch images)")),
        None => Err(format!("{t}: the part needs a data: URL, as {{\"type\": \"image_url\", \"image_url\": {{\"url\": \"data:...\"}}}}")),
    })
}

/// What can be refused about a request's images before it is queued.
pub fn check(messages: Option<&Value>) -> Result<(), String> {
    let mut n = 0;
    for m in messages.and_then(|m| m.as_array()).into_iter().flatten() {
        for p in m.get("content").and_then(|c| c.as_array()).into_iter().flatten() {
            if let Some(u) = p.as_object().and_then(part_url) {
                u?;
                n += 1;
            }
        }
    }
    if n > MAX_IMAGES {
        return Err(format!("{n} images in one request: at most {MAX_IMAGES}"));
    }
    Ok(())
}

fn data_url(u: &str) -> Result<Vec<u8>, String> {
    let (head, data) = u.split_once(',').ok_or("image: the data: URL has no data")?;
    if !head.to_ascii_lowercase().ends_with(";base64") {
        return Err("image: the data: URL must be base64".into());
    }
    if data.len() / 4 > MAX_FILE / 3 {
        return Err(format!("the image file is larger than {MAX_FILE} bytes"));
    }
    use base64::engine::{general_purpose::GeneralPurposeConfig, DecodePaddingMode, GeneralPurpose};
    const B64: GeneralPurpose = GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
    );
    let r = if data.bytes().any(|b| b.is_ascii_whitespace()) {
        B64.decode(data.bytes().filter(|b| !b.is_ascii_whitespace()).collect::<Vec<u8>>())
    } else {
        B64.decode(data)
    };
    r.map_err(|e| format!("image: the data: URL is not valid base64 ({e})"))
}

/// The images of recent requests, by the hash of their data: URL: a conversation sends its images again every turn.
#[derive(Default)]
pub struct Cache {
    /// oldest first
    kept: Vec<([u8; 32], Arc<Image>)>,
}

impl Cache {
    fn get(&mut self, url: &str, c: &Config, gone: &dyn Fn() -> bool) -> Result<Arc<Image>, String> {
        let key = sha256(url.as_bytes());
        if let Some(i) = self.kept.iter().position(|(k, _)| *k == key) {
            let e = self.kept.remove(i);
            self.kept.push(e);
            return Ok(self.kept.last().unwrap().1.clone());
        }
        let im = Arc::new(load(data_url(url)?, c, gone)?);
        self.kept.push((key, im.clone()));
        while self.kept.len() > 1 && self.kept.iter().map(|(_, i)| i.rgb.len()).sum::<usize>() > CACHE_BYTES {
            self.kept.remove(0);
        }
        Ok(im)
    }

    /// The images of a request, in order.
    pub fn load(&mut self, urls: &[String], c: &Config, gone: &dyn Fn() -> bool) -> Result<Vec<Arc<Image>>, String> {
        let mut pixels = 0;
        let mut out = vec![];
        for (i, u) in urls.iter().enumerate() {
            let im = self.get(u, c, gone).map_err(|e| if urls.len() > 1 { format!("image {}: {e}", i + 1) } else { e })?;
            pixels += im.w as u64 * im.h as u64;
            if pixels > MAX_REQUEST_PIXELS {
                return Err(format!("the request's images have more than {MAX_REQUEST_PIXELS} pixels together"));
            }
            out.push(im);
        }
        Ok(out)
    }
}

// ---- prompts with images ----

/// A prompt as the engine gets it, and as the prompt cache compares it.
#[derive(Default)]
pub struct Prompt {
    /// token ids; an image is a run of Config::pad, one per token of its features
    pub ids: Vec<u32>,
    /// the ids, but every image token replaced by bits of the image's hash with the top bit set (no token id has it):
    /// two prompts share a cached prefix only if their images are the same, not just the same size
    pub keys: Vec<u32>,
    /// the images by position: [start, end) in ids
    pub images: Vec<(usize, usize, Arc<Image>)>,
}

impl Prompt {
    /// `ids`: the tokenized chat with one `pad` per image.
    pub fn new(ids: Vec<u32>, images: Vec<Arc<Image>>, c: Option<&Config>) -> Result<Prompt, String> {
        let Some(c) = c.filter(|_| !images.is_empty()) else {
            return Ok(Prompt { keys: ids.clone(), ids, images: vec![] });
        };
        let pads = ids.iter().filter(|&&t| t == c.pad).count();
        if pads != images.len() {
            // text that spells the image token, or a template that leaves an image out
            return Err(format!("the prompt has {pads} image tokens for {} images", images.len()));
        }
        let mut p = Prompt::default();
        let mut it = images.into_iter();
        for t in ids {
            if t != c.pad {
                p.ids.push(t);
                p.keys.push(t);
                continue;
            }
            let im = it.next().unwrap();
            let (start, n) = (p.ids.len(), im.tokens(c.factor));
            p.ids.resize(start + n, c.pad);
            p.keys.extend((0..n).map(|i| {
                let w = i % 8 * 4;
                0x8000_0000 | u32::from_le_bytes(im.hash[w..w + 4].try_into().unwrap())
            }));
            p.images.push((start, start + n, im));
        }
        Ok(p)
    }

    /// The end of the prefill piece that starts at `a`: about `piece` tokens, never in the middle of an image.
    pub fn piece_end(&self, a: usize, piece: usize) -> usize {
        let b = (a + piece).min(self.ids.len());
        match self.images.iter().find(|(s, e, _)| *s < b && b < *e) {
            Some(&(s, e, _)) => if s > a { s } else { e },
            None => b,
        }
    }

    /// The `prefill` fields for tokens [a, b).
    pub fn prefill_fields(&self, a: usize, b: usize) -> Map<String, Value> {
        let mut f = Map::new();
        f.insert("ids".into(), json!(self.ids[a..b]));
        // always the batched path: split-invariant, so a cached prefix plus this prefill == a fresh prefill
        f.insert("path".into(), json!("batched"));
        let images: Vec<Value> = self.images.iter().filter(|(s, _, _)| (a..b).contains(s)).map(|(s, _, im)| {
            json!({"at": s - a, "width": im.w, "height": im.h, "hash": im.hex(),
                   "rgb": base64::engine::general_purpose::STANDARD.encode(&im.rgb)})
        }).collect();
        if !images.is_empty() {
            f.insert("images".into(), Value::Array(images));
        }
        f
    }
}

// ---- for the command line (src/main.mm) ----

/// Load an image file for `eryth --image FILE`, as the server would. Returns 0 and the pixels (free them with
/// eryth_image_free), or 1 and the reason in err.
///
/// # Safety
/// model and path must be C strings, w, h and rgb valid pointers, err a buffer of errn > 0 bytes.
#[no_mangle]
pub unsafe extern "C" fn eryth_image_load(
    model: *const c_char, path: *const c_char, min_pixels: u64, max_pixels: u64, w: *mut u32, h: *mut u32,
    rgb: *mut *mut u8, err: *mut c_char, errn: usize,
) -> c_int {
    let s = |p: *const c_char| CStr::from_ptr(p).to_string_lossy().into_owned();
    let run = || -> Result<Image, String> {
        let cap = if max_pixels == 0 { DEFAULT_MAX_PIXELS } else { max_pixels };
        check_limits(min_pixels, cap)?;
        let c = Config::load(Path::new(&s(model)), min_pixels, cap).ok_or("this model takes no images")?;
        let mut file = vec![];
        let f = std::fs::File::open(s(path)).map_err(|e| e.to_string())?;
        f.take(MAX_FILE as u64 + 1).read_to_end(&mut file).map_err(|e| e.to_string())?;
        load(file, &c, &|| false)
    };
    match run() {
        Ok(im) => {
            (*w, *h) = (im.w, im.h);
            *rgb = Box::into_raw(im.rgb.into_boxed_slice()) as *mut u8;
            0
        }
        Err(e) => {
            let b = &e.as_bytes()[..e.len().min(errn - 1)];
            std::ptr::copy_nonoverlapping(b.as_ptr(), err as *mut u8, b.len());
            *err.add(b.len()) = 0;
            1
        }
    }
}

/// # Safety
/// rgb must come from eryth_image_load, with the w and h it returned.
#[no_mangle]
pub unsafe extern "C" fn eryth_image_free(rgb: *mut u8, w: u32, h: u32) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(rgb, w as usize * h as usize * 3)));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32, v: u8) -> Arc<Image> {
        Arc::new(Image::new(w, h, vec![v; (w * h * 3) as usize]))
    }

    #[test]
    fn smart_resize_matches_the_reference() {
        // transformers 5.27.1, smart_resize(h, w, 32, 65536, 4194304) as (w, h)
        let r = |w, h| smart_resize(w, h, 32, 65536, 4 << 20);
        assert_eq!(r(640, 480), Ok((640, 480)));
        assert_eq!(r(48, 16), Ok((448, 160)));
        assert_eq!(r(1008, 720), Ok((1024, 704))); // 31.5 and 22.5: ties go to even
        assert!(r(4032, 3024).unwrap().0 * r(4032, 3024).unwrap().1 <= 4 << 20);
        assert!(r(2010, 10).is_err());
        assert!(r(0, 10).is_err());
    }

    #[test]
    fn grid_resize_matches_the_reference() {
        // transformers' MuseGlimmerImageProcessor (tools/glimmer_vision_ref.py sizes) as (w, h)
        let r = |w, h| grid_resize(w, h, 28, 4096 * 784);
        assert_eq!(r(640, 480), Ok((644, 476)));
        assert_eq!(r(3000, 2250), Ok((2044, 1540))); // 73 x 55 tokens
        assert_eq!(r(10, 300), Ok((28, 308)));
        assert_eq!(r(500, 500), Ok((504, 504))); // 17 x 17 and 18 x 18 are as near: the larger one
        assert_eq!(r(5, 5), Ok((28, 28)));
        assert!(r(5000, 5000).unwrap().0 <= 64 * 28);
        assert!(r(2010, 10).is_err());
        assert!(r(0, 10).is_err());
    }

    #[test]
    fn glimmer_marks_its_images() {
        let c = Config { prep: Prep::Glimmer, pad: 9, factor: 28, min_pixels: 784, max_pixels: 784 };
        assert_eq!(c.mark("a<|patch|>b<|patch|>".into()),
                   "a<|image_start|><|patch|><|image_end|>b<|image_start|><|patch|><|image_end|>");
        assert_eq!(Config { prep: Prep::Qwen, ..c }.mark("a<|patch|>".into()), "a<|patch|>");
    }

    #[test]
    fn prompts_expand_and_split_at_images() {
        let c = Config { prep: Prep::Qwen, pad: 9, factor: 32, min_pixels: 1, max_pixels: 1 << 20 };
        let (a, b) = (image(64, 64, 1), image(64, 64, 2));
        let p = Prompt::new(vec![1, 9, 2, 9, 3], vec![a.clone(), b], Some(&c)).unwrap();
        assert_eq!(p.ids, [1, 9, 9, 9, 9, 2, 9, 9, 9, 9, 3]);
        assert_eq!((p.keys[0], p.keys[5], p.keys[10]), (1, 2, 3));
        assert!(p.keys[1..5].iter().all(|k| k >> 31 == 1));
        assert_ne!(p.keys[1..5], p.keys[6..10]);
        assert_eq!((p.piece_end(0, 3), p.piece_end(1, 2), p.piece_end(5, 3), p.piece_end(0, 5)), (1, 5, 6, 5));
        assert_eq!(p.piece_end(6, 100), 11);
        assert!(Prompt::new(vec![1, 9, 9], vec![a], Some(&c)).is_err());
        // without images the ids are left alone, whatever they spell
        assert_eq!(Prompt::new(vec![1, 9], vec![], Some(&c)).unwrap().ids, [1, 9]);
    }

    #[test]
    fn only_data_urls() {
        let url = |u: &str| check(Some(&json!([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": u}}]}])));
        assert!(url("data:image/png;base64,AAAA").is_ok());
        for u in ["http://localhost/a.png", "https://example.com/a.png", "file:///etc/passwd", "/etc/passwd", ""] {
            assert!(url(u).is_err(), "{u}");
        }
        assert!(data_url("data:image/png,abc").is_err());
        assert!(data_url("data:image/png;base64,@@@@").is_err());
        assert_eq!(data_url("data:image/png;base64,QU\nJD").unwrap(), b"ABC");
        assert_eq!(data_url("data:;base64,QUI").unwrap(), b"AB");
    }
}
