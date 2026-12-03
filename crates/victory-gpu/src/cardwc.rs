//! The title's write-combined memory as the card's own (`VICTORY_WC_CARD=1`,
//! B step 1): a committed write-combined allocation of the title is made a
//! heap in the card's memory that the CPU maps (`GPU_UPLOAD`, resizable BAR),
//! mapped at the very address the title gets, so that the title's CPU writes
//! go straight into the card's memory and shaders read and write it there.
//! Buffers and windows over it are placed in that heap ([`place_for`]):
//! nothing is copied up, asked about, protected or landed for it.
//!
//! What measured it (cool-fox NOTES, 2026-12-03): the `bar_at` probe (the
//! mapping lands in a hole left for it once every other free stretch of 1 GiB
//! or more is reserved for the moment, xcl's grooming; 2,200 MB in one heap;
//! the CPU writes it at ~20 GB/s and reads it at 6 MB/s), and the census of
//! who reads the title's write-combined heap (wc62-wc64): our code only for
//! the copies, the landing and presence probes, the title 2-43 point reads
//! per 2 s at the parking spot, up to ~170 a frame after loading.
//!
//! What the system allows there (`bar_at guards`, 2026-12-03): no write
//! watch, no guard, no protection change (all refused, error 87), so the
//! title's CPU writes into it are not seen; a plain copy reads it at
//! 24 MB/s, 32-byte streaming loads at ~0.8 GB/s ([`read`], which every read
//! of ours there goes through: `crate::host`'s reads of title memory).
//!
//! Bail-out: anything short of the mapping in the hole (no device, no room in
//! the card's budget, over [`most`], the heap or buffer refused, the mapping
//! elsewhere) leaves the memory to the caller, who allocates it as before.
//! Once the title has the memory it is the title's: it cannot be taken back
//! while the run lasts.

use std::ffi::c_void;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualFree, VirtualQuery,
};

const K64: usize = 64 << 10;

/// `VICTORY_WC_CARD=1`: see the file.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_CARD").is_some_and(|v| v == "1"))
}

/// The most bytes made so (`VICTORY_WC_CARD_MB`, 3072 MB by default).
fn most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_WC_CARD_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(3072) << 20)
}

/// What must stay free of the card's budget besides the heap (4 GiB).
const HEADROOM: u64 = 4 << 30;
/// Allocations under this are left as they are (1 MiB).
const LEAST: usize = 1 << 20;

struct CardHeap {
    base: usize,
    len: usize,
    heap: ID3D12Heap,
    buffer: ID3D12Resource,
    gpu: u64,
}

// SAFETY: Direct3D 12 objects are free-threaded.
unsafe impl Send for CardHeap {}
// SAFETY: as above.
unsafe impl Sync for CardHeap {}

static HEAPS: RwLock<Vec<CardHeap>> = RwLock::new(Vec::new());
static ANY: AtomicBool = AtomicBool::new(false);
static MADE: AtomicUsize = AtomicUsize::new(0);
/// Since the start: buffers and windows placed, their bytes.
static PLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The lowest first address and the highest end of the heaps: most
/// questions are answered without the lock.
static LOW: AtomicUsize = AtomicUsize::new(usize::MAX);
static HIGH: AtomicUsize = AtomicUsize::new(0);
/// Since the last memory line: bytes and microseconds (threads' sum) of our
/// CPU's reads there ([`read`]); of them the bytes of title copies, fills
/// and textures ([`counted`]).
static READS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// [`counted`]: title copies (`Step::Copy`), fills (`Step::Fill`), textures.
pub(crate) const COPY: usize = 2;
pub(crate) const FILL: usize = 3;
pub(crate) const TEXTURE: usize = 4;

/// Reserves, for the moment, every free stretch of 1 GiB or more of the
/// address space outside `[hole, hole + len)` (leaving 256 MiB at the start
/// of each for whatever else allocates meanwhile), so that the driver's
/// mapping of a heap of `len` bytes can only land in the hole (xcl's
/// `groom`). Returns the reservations.
fn groom(hole: usize, len: usize) -> Vec<usize> {
    let (top, mut a, mut got) = (0x7FFF_FFFE_0000usize, 0x1_0000usize, Vec::new());
    while a < top {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(a as *const c_void, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let (base, end) = (m.BaseAddress as usize, (m.BaseAddress as usize + m.RegionSize).min(top));
        a = end.max(a + 0x1000);
        if m.State != MEM_FREE || m.RegionSize < (1 << 30) {
            continue;
        }
        let s = ((base + 0xFFFF) & !0xFFFF).saturating_add(256 << 20);
        for (s, e) in [(s, end.min(hole)), (s.max(hole + len), end)] {
            let mut s = s;
            while s < e {
                let n = (e - s).min(1 << 40);
                // SAFETY: a reservation of free address space, released by `ungroom`.
                let p = unsafe { VirtualAlloc(s as *const c_void, n, MEM_RESERVE, PAGE_NOACCESS) };
                if !p.is_null() {
                    got.push(p as usize);
                }
                s += n;
            }
        }
    }
    got
}

fn ungroom(got: Vec<usize>) {
    for p in got {
        // SAFETY: a reservation `groom` made.
        unsafe { VirtualFree(p as *mut c_void, 0, MEM_RELEASE) };
    }
}

/// A `GPU_UPLOAD` heap of `len` bytes, one buffer over all of it that shaders
/// may read and write, and the buffer's CPU mapping.
fn make(device: &ID3D12Device, len: usize) -> windows::core::Result<(ID3D12Heap, ID3D12Resource, usize)> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: len as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
        Alignment: K64 as u64,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateHeap(&desc, &mut heap)? };
    let heap = heap.ok_or_else(windows::core::Error::empty)?;
    let buffer_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation in a live heap.
    unsafe { device.CreatePlacedResource(&heap, 0, &buffer_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
    let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: a buffer in a heap the CPU maps; nothing to read back.
    unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut p))? };
    Ok((heap, buffer, p as usize))
}

/// The title is to get committed write-combined memory of `len` bytes at
/// `hole`, which the caller has left free: card memory the CPU maps is made
/// and mapped there, zeroed. True if it is there now; false: nothing
/// changed, and the caller allocates as before.
pub fn title_memory_on_card(hole: usize, len: usize) -> bool {
    if !on() || len < LEAST || hole % K64 != 0 {
        return false;
    }
    let len = len.next_multiple_of(K64);
    let made = MADE.load(Ordering::Relaxed);
    if made + len > most() {
        tracing::warn!(mb = len >> 20, made_mb = made >> 20, "write-combined title memory left in the PC's memory: over VICTORY_WC_CARD_MB");
        return false;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    let memory = host.video_memory();
    if let Some([budget, usage, ..]) = memory
        && budget.saturating_sub(usage) < len as u64 + HEADROOM
    {
        tracing::warn!(
            mb = len >> 20,
            budget_mb = budget >> 20,
            usage_mb = usage >> 20,
            "write-combined title memory left in the PC's memory: no room in the card's budget"
        );
        return false;
    }
    let started = std::time::Instant::now();
    let groomed = groom(hole, len);
    let reservations = groomed.len();
    let result = make(&host.device, len);
    ungroom(groomed);
    let ms = started.elapsed().as_secs_f64() * 1e3;
    match result {
        Ok((heap, buffer, mapped)) if mapped == hole => {
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            crate::host::name(&buffer, || format!("title write-combined memory {hole:#x}+{len:#x} on the card"));
            HEAPS.write().unwrap_or_else(|e| e.into_inner()).push(CardHeap { base: hole, len, heap, buffer, gpu });
            LOW.fetch_min(hole, Ordering::Relaxed);
            HIGH.fetch_max(hole + len, Ordering::Relaxed);
            MADE.fetch_add(len, Ordering::Relaxed);
            ANY.store(true, Ordering::Release);
            tracing::info!(
                at = format_args!("{hole:#x}"),
                mb = len >> 20,
                reservations,
                ms = format_args!("{ms:.1}"),
                budget_mb = memory.map_or(0, |m| m[0] >> 20),
                usage_mb = memory.map_or(0, |m| m[1] >> 20),
                "write-combined title memory is the card's own at the title's address (VICTORY_WC_CARD=1)"
            );
            true
        }
        Ok((_heap, buffer, mapped)) => {
            // SAFETY: the mapping made above.
            unsafe { buffer.Unmap(0, None) };
            tracing::warn!(
                hole = format_args!("{hole:#x}"),
                mapped = format_args!("{mapped:#x}"),
                mb = len >> 20,
                reservations,
                "write-combined title memory left in the PC's memory: the card's mapping landed elsewhere"
            );
            false
        }
        Err(e) => {
            tracing::warn!(mb = len >> 20, error = %e, "write-combined title memory left in the PC's memory: the card refused the heap");
            false
        }
    }
}

/// Whether any title memory is the card's own.
pub(crate) fn any() -> bool {
    ANY.load(Ordering::Acquire)
}

/// The heap of title memory that is the card's own holding `[start, end)`:
/// its first address and bytes.
pub(crate) fn heap_of(start: usize, end: usize) -> Option<(usize, usize)> {
    if !any() {
        return None;
    }
    HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().find(|h| start >= h.base && end <= h.base + h.len).map(|h| (h.base, h.len))
}

/// Whether `[start, end)` lies in title memory that is the card's own.
pub(crate) fn contains(start: usize, end: usize) -> bool {
    any()
        && start >= LOW.load(Ordering::Relaxed)
        && end <= HIGH.load(Ordering::Relaxed)
        && HEAPS.read().unwrap_or_else(|e| e.into_inner()).iter().any(|h| start >= h.base && end <= h.base + h.len)
}

/// Copies `len` bytes of title memory that is the card's own at `src` to
/// `dst`: by 32-byte streaming loads where the processor has them (~0.8
/// GB/s; a plain copy 24 MB/s). `[src, src + len)` must lie in one heap
/// ([`contains`]); `dst` is `len` writable bytes of ours.
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    let started = std::time::Instant::now();
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2; the ranges as the caller vouches.
        unsafe { stream(src, dst, len) };
    } else {
        // SAFETY: as the caller vouches.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
    READS[0].fetch_add(len as u64, Ordering::Relaxed);
    READS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// [`read`] by streaming loads. Whole aligned 32-byte blocks are loaded: a
/// heap is 64 KiB aligned and long, so every block that holds one byte of
/// the range lies in it.
///
/// # Safety
/// `[src, src + len)` lies in one heap, `len > 0`; `dst` is `len` writable
/// bytes apart from it.
#[target_feature(enable = "avx2")]
unsafe fn stream(src: *const u8, dst: *mut u8, len: usize) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};
    let (start, end) = (src as usize, src as usize + len);
    let mut at = start & !31;
    if at < start {
        // SAFETY: as the caller vouches.
        unsafe { stream_part(at, start, end, dst) };
        at += 32;
    }
    while at + 128 <= end {
        // SAFETY: four whole blocks of the range; their places in `dst`.
        unsafe {
            let a = _mm256_stream_load_si256(at as *const __m256i);
            let b = _mm256_stream_load_si256((at + 32) as *const __m256i);
            let c = _mm256_stream_load_si256((at + 64) as *const __m256i);
            let d = _mm256_stream_load_si256((at + 96) as *const __m256i);
            let to = dst.add(at - start);
            _mm256_storeu_si256(to.cast(), a);
            _mm256_storeu_si256(to.add(32).cast(), b);
            _mm256_storeu_si256(to.add(64).cast(), c);
            _mm256_storeu_si256(to.add(96).cast(), d);
        }
        at += 128;
    }
    while at + 32 <= end {
        // SAFETY: a whole block of the range; its place in `dst`.
        unsafe { _mm256_storeu_si256(dst.add(at - start).cast(), _mm256_stream_load_si256(at as *const __m256i)) };
        at += 32;
    }
    if at < end {
        // SAFETY: as the caller vouches.
        unsafe { stream_part(at, start, end, dst) };
    }
}

/// The bytes of `[start, end)` in the aligned block at `at`, into their
/// place in `dst` (which starts at `start`).
///
/// # Safety
/// As [`stream`]; the block holds a byte of the range.
#[target_feature(enable = "avx2")]
unsafe fn stream_part(at: usize, start: usize, end: usize, dst: *mut u8) {
    use std::arch::x86_64::{__m256i, _mm256_storeu_si256, _mm256_stream_load_si256};
    let mut block = [0u8; 32];
    let (from, to) = (at.max(start), (at + 32).min(end));
    // SAFETY: a block in the heap; the bytes of the range in it to their place.
    unsafe {
        _mm256_storeu_si256(block.as_mut_ptr().cast(), _mm256_stream_load_si256(at as *const __m256i));
        std::ptr::copy_nonoverlapping(block.as_ptr().add(from - at), dst.add(from - start), to - from);
    }
}

/// Of the reads there ([`read`]): `len` bytes of `kind` ([`COPY`], [`FILL`],
/// [`TEXTURE`]) at `src`, if they lie there.
pub(crate) fn counted(kind: usize, src: usize, len: usize) {
    if contains(src, src + len) {
        READS[kind].fetch_add(len as u64, Ordering::Relaxed);
    }
}

/// Title memory `[start, start + len)` that is the card's own: the heap's
/// buffer, at the title memory's offset in it. `None` if it is not (or
/// only partly) such memory.
pub(crate) fn place_for(start: u64, len: u64) -> Option<crate::inplace::Placed> {
    if !any() {
        return None;
    }
    let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
    let (start, end) = (start as usize, (start + len.max(1)) as usize);
    let h = heaps.iter().find(|h| start >= h.base && end <= h.base + h.len)?;
    let bias = (start - h.base) as u64;
    PLACED[0].fetch_add(1, Ordering::Relaxed);
    PLACED[1].fetch_add(len, Ordering::Relaxed);
    Some(crate::inplace::Placed { buffer: h.buffer.clone(), heap: h.heap.clone(), gpu: h.gpu + bias, bias })
}

/// For the memory line: what is the card's own, and what was placed in it.
pub(crate) fn line() -> Option<String> {
    if !any() {
        return None;
    }
    static FRAME: AtomicU64 = AtomicU64::new(0);
    let now = crate::frame::current();
    let frames = now.saturating_sub(FRAME.swap(now, Ordering::Relaxed)).max(1) as f64;
    let r: Vec<f64> = READS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let mb = |v: f64| v / f64::from(1u32 << 20);
    let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
    Some(format!(
        "write-combined title memory on the card (VICTORY_WC_CARD=1): {} heaps {} MB; placed in them since the start {} buffers and windows ({} MB asked); \
         our CPU's reads there per frame: {:.2} MB in {:.2} ms (threads' sum), of them title copies {:.2} MB, fills {:.2} MB, textures {:.2} MB",
        heaps.len(),
        heaps.iter().map(|h| h.len).sum::<usize>() >> 20,
        PLACED[0].load(Ordering::Relaxed),
        PLACED[1].load(Ordering::Relaxed) >> 20,
        mb(r[0]),
        r[1] / 1000.0,
        mb(r[COPY]),
        mb(r[FILL]),
        mb(r[TEXTURE]),
    ))
}
