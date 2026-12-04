//! The frame check (`VICTORY_FRAME_CHECK=<file>`), release builds too:
//! [`STRIPS`] strips of [`ROWS`] rows of every presented picture are read
//! back, and per frame the detail (the mean brightness step between
//! neighbouring pixels) and the brightness of [`CELLS`] cells across each
//! strip are weighed against the median of the [`HISTORY`] frames before.
//! Each frame goes to `<file>` as a line of CSV, beside counters of what can
//! take textures away from the picture (slots given the gray stand-in, by
//! what gave it, slots shown late, textures the sweep let go of and made
//! again). A frame where a quarter of the cells with detail lost more than
//! half of it, or whose mean brightness moved by more than a tenth, is
//! logged; the first of a run of such frames is an event, and the strips of
//! the frame before it, of its first frame and of the first frame after it
//! are saved at half their size as PPM pictures beside `<file>` (at most
//! [`SAVED_EVENTS`] events).
//!
//! A blip: one frame where at least [`BLIP_CELLS`] cells moved in brightness
//! by more than 40 of 255 while the frames before and after it moved in at
//! most [`QUIET_CELLS`] (a building or the trees gone for a frame while the
//! camera turns, 2026-12-04: about 6-13 of 96 cells, the neighbours 0-1).
//! Logged, and the three frames' strips saved as `bNNN-*.ppm`.
//!
//! 2026-12-04: textures vanished for about 0.1 s every 2-3 s while the
//! camera turned, and shots of the window (PrintWindow, every 100 ms) did
//! not catch them.

use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, mpsc};

use windows::Win32::Graphics::Direct3D12::*;

/// Strips read back per frame, spread over the picture's height.
const STRIPS: u32 = 6;
/// Rows per strip: tall enough to see what went in the saved strips.
const ROWS: u32 = 64;
/// Cells across a strip.
const CELLS: usize = 16;
/// Frames a cell is weighed against.
const HISTORY: usize = 10;
/// A cell has detail: so much mean step between neighbouring pixels (of 255).
const FLOOR: f32 = 3.0;
/// Events whose strips are saved.
const SAVED_EVENTS: u32 = 60;
/// A blip's cells, and its neighbours' at most.
const BLIP_CELLS: usize = 5;
const QUIET_CELLS: usize = 3;

/// A frame kept for the next: its strips and how many cells jumped.
struct Kept {
    frame: u64,
    ms: u64,
    rgb: Vec<u8>,
    jumped: usize,
    lost: usize,
    delta: [u64; COUNTS],
}

fn path() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let p = std::env::var_os("VICTORY_FRAME_CHECK").filter(|v| !v.is_empty())?;
        let p = PathBuf::from(p);
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        tracing::info!(file = %p.display(), "frame check (VICTORY_FRAME_CHECK): every presented picture's strips weighed");
        Some(p)
    })
    .as_ref()
}

/// Whether frames are checked.
pub(crate) fn on() -> bool {
    path().is_some()
}

/// Strips on their way back.
pub(crate) struct Taken {
    buffer: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    /// The picture's width and format.
    width: u32,
    format: i32,
}

struct Job {
    frame: u64,
    taken: Taken,
    /// The submission that copies it (0: wait for those begun when it was sent).
    flown: u64,
    ms: u64,
    counts: [u64; COUNTS],
}

/// Stand-ins given since the frame check's thread last wrote them down
/// ([`standin`]): lines of `<file>.standins.csv`.
static STANDINS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// A slot was given the gray stand-in (`given`; else a null view) for
/// `why` (`upload`, `written`), having shown a texture (`had`): noted with
/// the time, the frame and what the view it stands for is (`what`).
pub(crate) fn standin(why: &str, given: bool, had: bool, index: u32, what: impl FnOnce() -> String) {
    if !standins_on() {
        return;
    }
    let mut what = what().replace(['"', ','], " ");
    what.truncate(160);
    let line = format!(
        "{},{},{why},{},{},{index},{what}",
        crate::host::now_ms(),
        crate::frame::current(),
        u8::from(given),
        u8::from(had)
    );
    let mut lines = STANDINS.lock().unwrap_or_else(|e| e.into_inner());
    if lines.len() < 200_000 {
        lines.push(line);
    }
}

/// Whether [`standin`] writes stand-ins down (`VICTORY_FRAME_CHECK_STANDINS=1`
/// beside `VICTORY_FRAME_CHECK`). Its lock alone took the blips of a
/// -NoSoftPages turn from about 30 to 5 (fcsti, 2026-12-04).
fn standins_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && std::env::var_os("VICTORY_FRAME_CHECK_STANDINS").is_some_and(|v| v == "1"))
}

/// Read-back buffers not in use.
static FREE: Mutex<Vec<Taken>> = Mutex::new(Vec::new());
/// Frames on their way; and frames not checked for that many on their way.
static WAITING: AtomicU64 = AtomicU64::new(0);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

fn bytes_per_pixel(format: i32) -> Option<u32> {
    match format {
        // R16G16B16A16 float.
        10 => Some(8),
        // R10G10B10A2, R8G8B8A8, B8G8R8A8 (typeless, unorm, sRGB).
        23..=25 | 27..=29 | 87 | 90 | 91 => Some(4),
        _ => None,
    }
}

/// Records the read-back of `texture`'s strips (in the copy-source state).
pub(crate) fn take(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource) -> Option<Taken> {
    if !on() {
        return None;
    }
    if WAITING.load(Relaxed) > 12 {
        SKIPPED.fetch_add(1, Relaxed);
        return None;
    }
    // SAFETY: a live texture.
    let desc = unsafe { texture.GetDesc() };
    let (width, height, format) = (desc.Width as u32, desc.Height, desc.Format.0);
    if bytes_per_pixel(format).is_none() || height < STRIPS * ROWS * 2 || desc.SampleDesc.Count != 1 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(format, width, height, "frame check: this picture is not read (its format or size)"));
        return None;
    }
    let free = {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        free.retain(|t| t.width == width && t.format == format);
        free.pop()
    };
    let taken = match free {
        Some(t) => t,
        None => {
            let strips = D3D12_RESOURCE_DESC { Height: STRIPS * ROWS, DepthOrArraySize: 1, MipLevels: 1, ..desc };
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0;
            // SAFETY: outputs for one subresource.
            unsafe { device.GetCopyableFootprints(&strips, 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total)) };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let buffer_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buffer)
                    .ok()?;
            }
            Taken { buffer: buffer?, footprint, width, format }
        }
    };
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(&taken.buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: taken.footprint },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    for s in 0..STRIPS {
        let top = (2 * s + 1) * height / (2 * STRIPS) - ROWS / 2;
        let from_box = D3D12_BOX { left: 0, top, front: 0, right: width, bottom: top + ROWS, back: 1 };
        // SAFETY: an open list, live resources, a box within the picture.
        unsafe { list.CopyTextureRegion(&to, 0, s * ROWS, 0, &from, Some(&from_box)) };
    }
    Some(taken)
}

/// Counters sampled at each present: slots given the gray stand-in after
/// having shown a texture, by what gave it (5); all slots given it; slots
/// shown late; textures the sweep let go of; of them made again.
/// Then draws and dispatches recorded, of them not run on the host, and
/// indirect executions asked for.
/// Then null stand-ins, late slots given the neutral texture meanwhile and
/// those not shown any more, slots rewritten with another texture (moved,
/// sized, other, none, kept), stale slots and unmapped ones made null.
const COUNTS: usize = 23;
const COUNT_NAMES: [&str; COUNTS] = [
    "gray_waits", "gray_upload", "gray_lists", "gray_gone", "gray_kept", "gray_all", "late", "swept", "swept_again", "draws",
    "dispatches", "dropped", "indirect", "null_standin", "late_neutral", "late_gone", "rewritten_moved", "rewritten_sized",
    "rewritten_other", "rewritten_none", "rewritten_kept", "stale", "unmapped_null",
];

fn counts() -> [u64; COUNTS] {
    let d = crate::descriptor::host::frame_check_counts();
    let v = crate::vram::frame_check_counts();
    let l = crate::list::frame_check_counts();
    let r = crate::draw::frame_check_counts();
    [
        d[0], d[1], d[2], d[3], d[4], d[5], d[6], v[0], v[1], l[0], l[1], r[0], r[1], d[7], d[8], d[9], d[10], d[11], d[12], d[13], d[14],
        d[15], d[16],
    ]
}

/// The list with `taken` went to the card as submission `flown` (0: wait for
/// those begun now). `frame`: the frame it shows.
pub(crate) fn sent(taken: Taken, flown: u64, frame: u64) {
    static THREAD: OnceLock<Option<mpsc::Sender<Job>>> = OnceLock::new();
    let Some(to) = THREAD.get_or_init(|| {
        let (to, from) = mpsc::channel::<Job>();
        std::thread::Builder::new().name("frame check".into()).spawn(move || watch(&from)).ok().map(|_| to)
    }) else {
        return;
    };
    let flown = if flown == 0 { crate::host::submissions().0 } else { flown };
    WAITING.fetch_add(1, Relaxed);
    let _ = to.send(Job { frame, taken, flown, ms: crate::host::now_ms(), counts: counts() });
}

fn half(h: u16) -> f32 {
    let e = i32::from((h >> 10) & 0x1f);
    let m = f32::from(h & 0x3ff);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => 1.0,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if h & 0x8000 != 0 { 0.0 } else { v }
}

/// One pixel as 8-bit RGB.
fn rgb(p: &[u8], format: i32) -> [u8; 3] {
    match format {
        10 => {
            let c = |i: usize| (half(u16::from_le_bytes([p[i * 2], p[i * 2 + 1]])).clamp(0.0, 1.0) * 255.0) as u8;
            [c(0), c(1), c(2)]
        }
        23..=25 => {
            let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
            [(v & 1023) >> 2, ((v >> 10) & 1023) >> 2, ((v >> 20) & 1023) >> 2].map(|c| c as u8)
        }
        87 | 90 | 91 => [p[2], p[1], p[0]],
        _ => [p[0], p[1], p[2]],
    }
}

/// The strips as 8-bit RGB rows, `width` pixels each.
fn decode(rows: &[u8], width: usize, pitch: usize, format: i32) -> Vec<u8> {
    let bpp = bytes_per_pixel(format).unwrap_or(4) as usize;
    let mut out = Vec::with_capacity(width * (STRIPS * ROWS) as usize * 3);
    for y in 0..(STRIPS * ROWS) as usize {
        let row = &rows[y * pitch..y * pitch + width * bpp];
        for p in row.chunks_exact(bpp) {
            out.extend(rgb(p, format));
        }
    }
    out
}

fn luma(p: &[u8]) -> f32 {
    (2.0 * f32::from(p[0]) + 5.0 * f32::from(p[1]) + f32::from(p[2])) / 8.0
}

/// Per cell (strip by strip, [`CELLS`] across): the mean step between
/// neighbouring pixels (across and down) and the mean brightness.
fn weigh(rgb: &[u8], width: usize) -> (Vec<f32>, Vec<f32>) {
    let l: Vec<f32> = rgb.chunks_exact(3).map(luma).collect();
    let cells = STRIPS as usize * CELLS;
    let (mut detail, mut bright) = (vec![0.0f32; cells], vec![0.0f32; cells]);
    let rows = ROWS as usize;
    for s in 0..STRIPS as usize {
        for c in 0..CELLS {
            let (x0, x1) = (c * width / CELLS, ((c + 1) * width / CELLS).min(width));
            let (mut steps, mut sum, mut n) = (0.0f32, 0.0f32, 0u32);
            for r in 0..rows {
                let y = s * rows + r;
                for x in x0..x1 {
                    let here = l[y * width + x];
                    sum += here;
                    if x + 1 < x1 {
                        steps += (l[y * width + x + 1] - here).abs();
                    }
                    if r + 1 < rows {
                        steps += (l[(y + 1) * width + x] - here).abs();
                    }
                    n += 1;
                }
            }
            let n = n.max(1) as f32;
            detail[s * CELLS + c] = steps / (2.0 * n);
            bright[s * CELLS + c] = sum / n;
        }
    }
    (detail, bright)
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// Against the frames before: cells with detail (their median over the
/// floor), of them those that lost more than half of it, and cells whose
/// brightness moved by more than 40 of 255.
fn judge(history: &VecDeque<(Vec<f32>, Vec<f32>)>, detail: &[f32], bright: &[f32]) -> (usize, usize, usize) {
    let (mut base, mut lost, mut jumped) = (0, 0, 0);
    for n in 0..detail.len() {
        let d = median(history.iter().map(|(d, _)| d[n]).collect());
        let b = median(history.iter().map(|(_, b)| b[n]).collect());
        if d >= FLOOR {
            base += 1;
            if detail[n] * 2.0 < d {
                lost += 1;
            }
        }
        if (bright[n] - b).abs() > 40.0 {
            jumped += 1;
        }
    }
    (base, lost, jumped)
}

/// The strips at half their size.
fn save(dir: &std::path::Path, name: &str, rgb: &[u8], width: usize) {
    let (w, h) = (width / 2, (STRIPS * ROWS) as usize / 2);
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let at = |yy: usize, xx: usize| u32::from(rgb[(yy * width + xx) * 3 + c]);
                let s = at(2 * y, 2 * x) + at(2 * y, 2 * x + 1) + at(2 * y + 1, 2 * x) + at(2 * y + 1, 2 * x + 1);
                ppm.push((s / 4) as u8);
            }
        }
    }
    let _ = std::fs::write(dir.join(name), ppm);
}

fn watch(from: &mpsc::Receiver<Job>) {
    let Some(path) = path() else { return };
    let Ok(file) = std::fs::File::create(path) else {
        tracing::warn!(file = %path.display(), "frame check: the file was not made");
        return;
    };
    let shots = path.with_extension("shots");
    let _ = std::fs::create_dir_all(&shots);
    let mut out = std::io::BufWriter::new(file);
    let mut standins =
        if standins_on() { std::fs::File::create(path.with_extension("standins.csv")).ok().map(std::io::BufWriter::new) } else { None };
    if let Some(s) = standins.as_mut() {
        let _ = writeln!(s, "ms,title_frame,why,given,had,slot,view");
    }
    let _ = writeln!(out, "frame,ms,detail,bright,bright_median,base,lost,jumped,flagged,{}", COUNT_NAMES.join(","));
    let mut history: VecDeque<(Vec<f32>, Vec<f32>)> = VecDeque::new();
    // The two frames before this one.
    let mut recent: VecDeque<Kept> = VecDeque::new();
    let (mut blips, mut blips_saved, mut last_blip_ms) = (0u64, 0u32, 0u64);
    let mut last_counts: Option<[u64; COUNTS]> = None;
    let mut in_event = false;
    let (mut frames, mut flagged, mut events, mut saved) = (0u64, 0u64, 0u64, 0u32);
    let mut last_event_ms = 0u64;
    let mut told = crate::host::now_ms();
    let mut since_flush = 0;
    while let Ok(job) = from.recv() {
        while crate::host::submissions().1 < job.flown {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let f = job.taken.footprint.Footprint;
        let width = job.taken.width as usize;
        let mut data = std::ptr::null_mut();
        // SAFETY: the copy has run; the mapping spans the footprint's rows.
        let rgb = unsafe {
            if job.taken.buffer.Map(0, None, Some(&mut data)).is_err() {
                WAITING.fetch_sub(1, Relaxed);
                continue;
            }
            let rows = std::slice::from_raw_parts(data.cast::<u8>(), f.RowPitch as usize * f.Height as usize);
            let rgb = decode(rows, width, f.RowPitch as usize, job.taken.format);
            job.taken.buffer.Unmap(0, None);
            rgb
        };
        FREE.lock().unwrap_or_else(|e| e.into_inner()).push(job.taken);
        WAITING.fetch_sub(1, Relaxed);
        if recent.back().is_some_and(|k| k.frame + 1 != job.frame) {
            history.clear();
            recent.clear();
        }
        let (detail, bright) = weigh(&rgb, width);
        let delta = last_counts.map_or([0; COUNTS], |l| std::array::from_fn(|i| job.counts[i].saturating_sub(l[i])));
        last_counts = Some(job.counts);
        frames += 1;
        let full = history.len() >= HISTORY;
        let (base, lost, jumped) = if full { judge(&history, &detail, &bright) } else { (0, 0, 0) };
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
        let (now_bright, was_bright) = (mean(&bright), median(history.iter().map(|(_, b)| mean(b)).collect()));
        let moved = full && (now_bright - was_bright).abs() > (was_bright * 0.1).max(2.5);
        let flag = (base >= 12 && lost * 4 >= base) || moved;
        let _ = writeln!(
            out,
            "{},{},{:.2},{:.1},{:.1},{base},{lost},{jumped},{},{}",
            job.frame,
            job.ms,
            mean(&detail),
            now_bright,
            was_bright,
            u8::from(flag),
            delta.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
        );
        if let Some(s) = standins.as_mut() {
            let lines = std::mem::take(&mut *STANDINS.lock().unwrap_or_else(|e| e.into_inner()));
            for line in lines {
                let _ = writeln!(s, "{line}");
            }
        }
        since_flush += 1;
        if since_flush >= 60 {
            since_flush = 0;
            let _ = out.flush();
            if let Some(s) = standins.as_mut() {
                let _ = s.flush();
            }
        }
        if flag {
            flagged += 1;
            tracing::info!(
                "frame check: frame {} at {:.2} s: {lost} of {base} cells with detail lost over half of it, {jumped} cells jumped in brightness, the mean brightness {now_bright:.1} against {was_bright:.1}; since the frame before {}",
                job.frame,
                job.ms as f64 / 1e3,
                COUNT_NAMES.iter().zip(delta).filter(|(_, d)| *d > 0).map(|(n, d)| format!("{n} {d}")).collect::<Vec<_>>().join(", ")
            );
            if !in_event {
                events += 1;
                tracing::info!(
                    "frame check: event {events} begins at frame {} at {:.2} s, {:.2} s after the one before",
                    job.frame,
                    job.ms as f64 / 1e3,
                    job.ms.saturating_sub(last_event_ms) as f64 / 1e3
                );
                last_event_ms = job.ms;
                if saved < SAVED_EVENTS {
                    saved += 1;
                    if let Some(k) = recent.back() {
                        save(&shots, &format!("e{saved:03}-a-before-f{}.ppm", k.frame), &k.rgb, width);
                    }
                    save(&shots, &format!("e{saved:03}-b-now-f{}.ppm", job.frame), &rgb, width);
                }
            }
        } else if in_event && saved <= SAVED_EVENTS && saved > 0 {
            save(&shots, &format!("e{saved:03}-c-after-f{}.ppm", job.frame), &rgb, width);
        }
        in_event = flag;
        // Every frame, flagged too: the median holds through a few lost frames
        // and follows a lasting change (a cut) after half of [`HISTORY`].
        history.push_back((detail, bright));
        if history.len() > HISTORY {
            history.pop_front();
        }
        // The frame before this one a blip?
        if let [first, middle] = recent.make_contiguous()
            && middle.jumped >= BLIP_CELLS
            && first.jumped <= QUIET_CELLS
            && jumped <= QUIET_CELLS
        {
            blips += 1;
            tracing::info!(
                "frame check: blip {blips} at frame {} at {:.2} s, {:.2} s after the one before: {} cells jumped in brightness ({} and {jumped} in the frames around it), {} lost detail; since the frame before {}",
                middle.frame,
                middle.ms as f64 / 1e3,
                middle.ms.saturating_sub(last_blip_ms) as f64 / 1e3,
                middle.jumped,
                first.jumped,
                middle.lost,
                COUNT_NAMES.iter().zip(middle.delta).filter(|(_, d)| *d > 0).map(|(n, d)| format!("{n} {d}")).collect::<Vec<_>>().join(", ")
            );
            last_blip_ms = middle.ms;
            if blips_saved < SAVED_EVENTS {
                blips_saved += 1;
                save(&shots, &format!("b{blips_saved:03}-a-f{}.ppm", first.frame), &first.rgb, width);
                save(&shots, &format!("b{blips_saved:03}-b-f{}.ppm", middle.frame), &middle.rgb, width);
                save(&shots, &format!("b{blips_saved:03}-c-f{}.ppm", job.frame), &rgb, width);
            }
        }
        recent.push_back(Kept { frame: job.frame, ms: job.ms, rgb, jumped, lost, delta });
        if recent.len() > 2 {
            recent.pop_front();
        }
        if crate::host::now_ms().saturating_sub(told) > 5000 {
            told = crate::host::now_ms();
            tracing::info!(
                "frame check, since the start: {frames} frames checked, {flagged} flagged in {events} events, {blips} blips, {} not checked for frames on their way",
                SKIPPED.load(Relaxed)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_that_lost_its_detail_is_flagged() {
        let width = 256;
        let n = width * (STRIPS * ROWS) as usize;
        let textured: Vec<u8> = (0..n).flat_map(|i| if (i + i / width) % 2 == 0 { [200u8, 200, 200] } else { [20, 20, 20] }).collect();
        let flat = vec![110u8; n * 3];
        let (d, b) = weigh(&textured, width);
        let history: VecDeque<_> = std::iter::repeat_n((d.clone(), b.clone()), HISTORY).collect();
        let (base, lost, _) = judge(&history, &d, &b);
        assert_eq!((base, lost), (STRIPS as usize * CELLS, 0));
        let (fd, fb) = weigh(&flat, width);
        let (base, lost, _) = judge(&history, &fd, &fb);
        assert_eq!(lost, base);
    }

    #[test]
    fn pixels_of_each_format() {
        assert_eq!(rgb(&[1, 2, 3, 255], 28), [1, 2, 3]);
        assert_eq!(rgb(&[1, 2, 3, 255], 87), [3, 2, 1]);
        assert_eq!(rgb(&(1023u32 | (512 << 10)).to_le_bytes(), 24), [255, 128, 0]);
        let one = 0x3c00u16.to_le_bytes();
        assert_eq!(rgb(&[one[0], one[1], 0, 0, 0, 0, 0, 0], 10), [255, 0, 0]);
    }
}
