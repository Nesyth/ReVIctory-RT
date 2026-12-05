//! Process allocator fast paths:
//!
//! - Small and medium blocks (`< 1 MiB`) go to `mimalloc` (`VICTORY_MIMALLOC`,
//!   on; `0`: the Windows process heap via `std::alloc::System`), avoiding
//!   cross-thread contention on `RtlAllocateHeap`'s heap lock.
//! - Big blocks (`>= 1 MiB`) go straight to `VirtualAlloc` with a size-class
//!   reuse cache (`VICTORY_BIG_DIRECT`, on; `VICTORY_BIG_KEEP`, on).
//!
//! Whether a block takes the big-block path follows from its layout alone (size
//! and alignment), and the backing allocator (`mimalloc` vs `System`) is decided
//! once at the first allocation without allocating.

use std::alloc::{GlobalAlloc, Layout, System};

#[cfg(windows)]
use mimalloc::MiMalloc;

/// Blocks of this many bytes and more are asked of the system directly.
pub(crate) const BIG: usize = 1 << 20;
/// The system's granularity: alignments up to it are met.
const GRANULE: usize = 64 << 10;

/// Bit 0: decided; bit 1: blocks asked directly; bit 2: kept for reuse
/// ([`kept`]); bit 3: `mimalloc` backs non-direct blocks (`VICTORY_MIMALLOC`,
/// on; `0`: `std::alloc::System`). Decided once, at the first allocation.
static ON: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn state() -> u8 {
    use std::sync::atomic::Ordering::Relaxed;
    let state = ON.load(Relaxed);
    if state & 1 != 0 {
        return state;
    }
    let mut decided = 1;
    if !switched_off("VICTORY_BIG_DIRECT") {
        decided |= 2;
        if !switched_off("VICTORY_BIG_KEEP") {
            decided |= 4;
        }
    }
    if !switched_off("VICTORY_MIMALLOC") {
        decided |= 8;
    }
    // The first reader decides; every later call sees that.
    let _ = ON.compare_exchange(0, decided, Relaxed, Relaxed);
    ON.load(Relaxed)
}

fn on() -> bool {
    state() & 2 != 0
}

#[cfg(windows)]
fn use_mimalloc() -> bool {
    state() & 8 != 0
}

/// Whether big blocks let go are kept for the next of their size class
/// (`VICTORY_BIG_KEEP`, on; `0`: given back at once).
///
/// Asked and given back each time, they were calls for virtual memory, each
/// waiting for the process's address-space lock, which the page copier's
/// mappings and unmappings wait for too: 8.7 s of `VirtualAlloc` and
/// `VirtualFree` over 60 s of the threads' time in the freezes of
/// play-20261127-184149 (lists' maps of table entries made and let go with
/// their lists, DirectStorage's destination buffers, the sweep's lists),
/// while the copier went at 0.3-0.7 ms a page. Blocks are made at the size
/// of their class (four classes for each power of two: at most a quarter
/// more), and up to [`KEPT_BYTES`] of them kept, none over [`KEPT_LARGEST`].
fn keeping() -> bool {
    state() & 4 != 0
}

/// `name=0` in the environment, read without allocating.
#[cfg(windows)]
fn switched_off(name: &str) -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    // (Terminated: one zero more than the name's units.)
    let mut wide = [0u16; 64];
    for (to, from) in wide.iter_mut().take(63).zip(name.encode_utf16()) {
        *to = from;
    }
    let mut value = [0u16; 8];
    // SAFETY: a terminated name and a buffer of the size given.
    let n = unsafe { GetEnvironmentVariableW(wide.as_ptr(), value.as_mut_ptr(), value.len() as u32) };
    n == 1 && value[0] == u16::from(b'0')
}

#[cfg(not(windows))]
fn switched_off(_: &str) -> bool {
    true
}

/// The size a block of `size` bytes (at least [`BIG`]) is made at: rounded
/// up to a quarter of its power of two.
fn class(size: usize) -> usize {
    let top = usize::BITS - 1 - size.leading_zeros();
    let step = (1usize << top) / 4;
    size.div_ceil(step) * step
}

/// Bytes of kept blocks at most, and the largest block kept.
const KEPT_BYTES: usize = 64 << 20;
const KEPT_LARGEST: usize = 32 << 20;
/// Places for kept blocks.
const KEPT_PLACES: usize = 64;

/// Kept blocks (address and size; 0: a free place) and their bytes, under a
/// lock of its own that never allocates.
struct Kept {
    blocks: [(usize, usize); KEPT_PLACES],
    bytes: usize,
}

static KEPT: std::sync::Mutex<Kept> = std::sync::Mutex::new(Kept { blocks: [(0, 0); KEPT_PLACES], bytes: 0 });

/// Since the start: big blocks taken from the kept ones, made, kept, given
/// back.
pub(crate) static KEPT_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn kept() -> std::sync::MutexGuard<'static, Kept> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

/// A kept block of exactly `size` bytes (a class size), if there is one.
fn take_kept(size: usize) -> Option<*mut u8> {
    let mut kept = kept();
    let place = kept.blocks.iter().position(|&(at, s)| at != 0 && s == size)?;
    let (at, _) = std::mem::take(&mut kept.blocks[place]);
    kept.bytes -= size;
    Some(at as *mut u8)
}

/// Keeps the block at `at` of `size` bytes if there is room; whether it did.
fn keep(at: *mut u8, size: usize) -> bool {
    if size > KEPT_LARGEST {
        return false;
    }
    let mut kept = kept();
    if kept.bytes + size > KEPT_BYTES {
        return false;
    }
    let Some(place) = kept.blocks.iter().position(|&(at, _)| at == 0) else {
        return false;
    };
    kept.blocks[place] = (at as usize, size);
    kept.bytes += size;
    true
}

/// Asks the system for a block of `size` bytes, or takes a kept one.
fn make(size: usize, zeroed: bool) -> *mut u8 {
    let at = make_block(size, zeroed);
    #[cfg(windows)]
    if !at.is_null() && sites::on() {
        sites::made(at as usize, size);
    }
    at
}

fn make_block(size: usize, zeroed: bool) -> *mut u8 {
    use std::sync::atomic::Ordering::Relaxed;
    if !keeping() {
        return system_alloc(size);
    }
    let size = class(size);
    if let Some(at) = take_kept(size) {
        KEPT_COUNTS[0].fetch_add(1, Relaxed);
        if zeroed {
            // SAFETY: a block of ours of `size` bytes, nobody else's now.
            unsafe { std::ptr::write_bytes(at, 0, size) };
        }
        return at;
    }
    KEPT_COUNTS[1].fetch_add(1, Relaxed);
    system_alloc(size)
}

/// Lets go of a block [`make`] made for `size` bytes.
fn let_go(at: *mut u8, size: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    #[cfg(windows)]
    if sites::on() {
        sites::gone(at as usize);
    }
    if keeping() && keep(at, class(size)) {
        KEPT_COUNTS[2].fetch_add(1, Relaxed);
        return;
    }
    KEPT_COUNTS[3].fetch_add(1, Relaxed);
    system_free(at);
}

/// Releases all cached >= 1 MiB virtual blocks back to the OS immediately.
pub(crate) fn trim() {
    use std::sync::atomic::Ordering::Relaxed;
    let mut to_free = [(0usize, 0usize); KEPT_PLACES];
    let mut count = 0usize;
    {
        let mut k = kept();
        for slot in &mut k.blocks {
            if slot.0 != 0 {
                to_free[count] = std::mem::take(slot);
                count += 1;
            }
        }
        k.bytes = 0;
    }
    for &(at, _) in &to_free[..count] {
        KEPT_COUNTS[3].fetch_add(1, Relaxed);
        system_free(at as *mut u8);
    }
}

/// Periodically drains cached >= 1 MiB blocks (every 15 s) so burst
/// allocations do not stay committed indefinitely.
#[cfg(windows)]
pub(crate) fn trim_periodic() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if now < last + 15_000 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    trim();
}

/// Forces `mimalloc` to purge unused segments back to the OS when `mimalloc`
/// is the active backing allocator (a no-op on `std::alloc::System`).
#[cfg(windows)]
pub(crate) fn collect_mimalloc() {
    if !use_mimalloc() {
        return;
    }
    unsafe extern "C" {
        fn mi_collect(force: bool);
    }
    // SAFETY: `mi_collect` is thread-safe and linked via the `mimalloc` crate.
    unsafe { mi_collect(true) };
}

/// Whether a block of `layout` is asked of the system directly.
fn direct(layout: &Layout) -> bool {
    layout.size() >= BIG && layout.align() <= GRANULE && on()
}

/// Small/medium allocation delegated to `mimalloc` (default on Windows) or `System`.
#[inline]
unsafe fn backing_alloc(layout: Layout, zeroed: bool) -> *mut u8 {
    #[cfg(windows)]
    if use_mimalloc() {
        // SAFETY: the caller's contract, passed on.
        return unsafe { if zeroed { MiMalloc.alloc_zeroed(layout) } else { MiMalloc.alloc(layout) } };
    }
    // SAFETY: the caller's contract, passed on.
    unsafe { if zeroed { System.alloc_zeroed(layout) } else { System.alloc(layout) } }
}

#[inline]
unsafe fn backing_dealloc(at: *mut u8, layout: Layout) {
    #[cfg(windows)]
    if use_mimalloc() {
        // SAFETY: the caller's contract, passed on.
        unsafe { MiMalloc.dealloc(at, layout) };
        return;
    }
    // SAFETY: the caller's contract, passed on.
    unsafe { System.dealloc(at, layout) }
}

#[inline]
unsafe fn backing_realloc(at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
    #[cfg(windows)]
    if use_mimalloc() {
        // SAFETY: the caller's contract, passed on.
        return unsafe { MiMalloc.realloc(at, layout, size) };
    }
    // SAFETY: the caller's contract, passed on.
    unsafe { System.realloc(at, layout, size) }
}

/// [`GlobalAlloc::alloc`] (`zeroed`: `alloc_zeroed`).
///
/// # Safety
/// As for [`GlobalAlloc::alloc`].
pub(crate) unsafe fn alloc(layout: Layout, zeroed: bool) -> *mut u8 {
    if direct(&layout) {
        return make(layout.size(), zeroed);
    }
    // SAFETY: the caller's contract, passed on.
    unsafe { backing_alloc(layout, zeroed) }
}

/// [`GlobalAlloc::dealloc`].
///
/// # Safety
/// As for [`GlobalAlloc::dealloc`].
pub(crate) unsafe fn dealloc(at: *mut u8, layout: Layout) {
    if direct(&layout) {
        let_go(at, layout.size());
        return;
    }
    // SAFETY: the caller's contract, passed on.
    unsafe { backing_dealloc(at, layout) }
}

/// [`GlobalAlloc::realloc`].
///
/// # Safety
/// As for [`GlobalAlloc::realloc`].
pub(crate) unsafe fn realloc(at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
    let Ok(new) = Layout::from_size_align(size, layout.align()) else {
        return std::ptr::null_mut();
    };
    if !direct(&layout) && !direct(&new) {
        // SAFETY: the caller's contract, passed on.
        return unsafe { backing_realloc(at, layout, size) };
    }
    // Made at its class's size: one of the same class fits as it is.
    if keeping() && direct(&layout) && direct(&new) && class(layout.size()) == class(size) {
        return at;
    }
    // SAFETY: a valid layout of a non-zero size (`realloc`'s contract).
    let moved = unsafe { alloc(new, false) };
    if !moved.is_null() {
        // SAFETY: both blocks hold at least the bytes copied; distinct blocks.
        unsafe {
            std::ptr::copy_nonoverlapping(at, moved, layout.size().min(size));
            dealloc(at, layout);
        }
    }
    moved
}

/// Where the big blocks alive now were asked for (`VICTORY_BIG_SITES=1`;
/// off: one load a big block): each block's stack is noted at its making
/// and its bytes counted to that stack until it is let go; [`report`] says
/// the stacks that hold the most. Fixed tables, nothing allocated.
#[cfg(windows)]
pub(crate) mod sites {
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::Relaxed};

    const FRAMES: usize = 12;
    const SITES: usize = 1024;
    const BLOCKS: usize = 1 << 16;
    /// A block place given back (probes go on past it).
    const GONE: usize = 1;

    static ON: AtomicU8 = AtomicU8::new(0);
    static KEYS: [AtomicUsize; SITES] = [const { AtomicUsize::new(0) }; SITES];
    static STACKS: [[AtomicUsize; FRAMES]; SITES] = [const { [const { AtomicUsize::new(0) }; FRAMES] }; SITES];
    /// Bytes and blocks alive by stack.
    static LIVE: [[AtomicUsize; 2]; SITES] = [const { [const { AtomicUsize::new(0) }; 2] }; SITES];
    static AT: [AtomicUsize; BLOCKS] = [const { AtomicUsize::new(0) }; BLOCKS];
    /// The block's stack (its place in [`KEYS`]) and size.
    static OF: [[AtomicUsize; 2]; BLOCKS] = [const { [const { AtomicUsize::new(0) }; 2] }; BLOCKS];
    /// Blocks and bytes not noted (a table full).
    static MISSED: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

    pub(crate) fn on() -> bool {
        let state = ON.load(Relaxed);
        if state != 0 {
            return state == 2;
        }
        use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
        let mut value = [0u16; 8];
        let wide: [u16; 18] = {
            let mut w = [0u16; 18];
            for (to, from) in w.iter_mut().zip("VICTORY_BIG_SITES".encode_utf16()) {
                *to = from;
            }
            w
        };
        // SAFETY: a terminated name and a buffer of the size given.
        let n = unsafe { GetEnvironmentVariableW(wide.as_ptr(), value.as_mut_ptr(), value.len() as u32) };
        let state = if n == 1 && value[0] == u16::from(b'1') { 2 } else { 1 };
        ON.store(state, Relaxed);
        state == 2
    }

    fn slot(at: usize) -> usize {
        (at >> 16).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (usize::BITS - 16)
    }

    /// Notes a block made at `at` of `size` bytes.
    pub(super) fn made(at: usize, size: usize) {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frames = [0usize; FRAMES];
        // SAFETY: room for `FRAMES` return addresses.
        let n = unsafe { RtlCaptureStackBackTrace(2, FRAMES as u32, frames.as_mut_ptr().cast(), std::ptr::null_mut()) };
        let mut key = 0xcbf2_9ce4_8422_2325usize;
        for &f in &frames[..n as usize] {
            key = (key ^ f).wrapping_mul(0x0100_0000_01b3);
        }
        let key = key | 2;
        let mut site = key % SITES;
        let mut found = None;
        for _ in 0..SITES {
            let k = KEYS[site].load(Relaxed);
            if k == key {
                found = Some(site);
                break;
            }
            if k == 0 && KEYS[site].compare_exchange(0, key, Relaxed, Relaxed).is_ok() {
                for (to, &f) in STACKS[site].iter().zip(&frames) {
                    to.store(f, Relaxed);
                }
                found = Some(site);
                break;
            }
            if KEYS[site].load(Relaxed) == key {
                found = Some(site);
                break;
            }
            site = (site + 1) % SITES;
        }
        let Some(site) = found else {
            MISSED[0].fetch_add(1, Relaxed);
            MISSED[1].fetch_add(size, Relaxed);
            return;
        };
        let mut place = slot(at);
        for _ in 0..BLOCKS {
            let a = AT[place].load(Relaxed);
            if (a == 0 || a == GONE) && AT[place].compare_exchange(a, at, Relaxed, Relaxed).is_ok() {
                OF[place][0].store(site, Relaxed);
                OF[place][1].store(size, Relaxed);
                LIVE[site][0].fetch_add(size, Relaxed);
                LIVE[site][1].fetch_add(1, Relaxed);
                return;
            }
            place = (place + 1) % BLOCKS;
        }
        MISSED[0].fetch_add(1, Relaxed);
        MISSED[1].fetch_add(size, Relaxed);
    }

    /// Notes the block at `at` let go.
    pub(super) fn gone(at: usize) {
        let mut place = slot(at);
        for _ in 0..BLOCKS {
            let a = AT[place].load(Relaxed);
            if a == 0 {
                return;
            }
            if a == at {
                let site = OF[place][0].load(Relaxed);
                let size = OF[place][1].load(Relaxed);
                LIVE[site][0].fetch_sub(size, Relaxed);
                LIVE[site][1].fetch_sub(1, Relaxed);
                AT[place].store(GONE, Relaxed);
                return;
            }
            place = (place + 1) % BLOCKS;
        }
    }

    /// The module of `address` and the offset in it.
    fn module(address: usize) -> (String, usize, bool) {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
            GetModuleHandleExW, GetModuleHandleW,
        };
        let mut module = std::ptr::null_mut();
        let mut path = [0u16; 260];
        // SAFETY: an address, no name; plain queries.
        unsafe {
            let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
            if GetModuleHandleExW(flags, address as *const u16, &mut module) == 0 {
                return ("?".into(), address, false);
            }
            let len = GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) as usize;
            let path = String::from_utf16_lossy(&path[..len]);
            let file = path.rsplit('\\').next().unwrap_or("?").to_string();
            (file, address - module as usize, module == GetModuleHandleW(std::ptr::null()))
        }
    }

    type FromAddress = unsafe extern "system" fn(*mut std::ffi::c_void, u64, *mut u64, *mut u8) -> i32;

    /// The system's symbol library, loaded at the first report.
    fn symbols() -> Option<(FromAddress, usize)> {
        static SYMBOLS: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
        let (f, process) = (*SYMBOLS.get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            type Initialize = unsafe extern "system" fn(*mut std::ffi::c_void, *const u16, i32) -> i32;
            type Options = unsafe extern "system" fn(u32) -> u32;
            // SAFETY: the system's own library and functions, by their names
            // and signatures.
            unsafe {
                let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
                if module.is_null() {
                    return None;
                }
                let options: Options = std::mem::transmute(GetProcAddress(module, c"SymSetOptions".as_ptr().cast())?);
                let initialize: Initialize = std::mem::transmute(GetProcAddress(module, c"SymInitializeW".as_ptr().cast())?);
                let from = GetProcAddress(module, c"SymFromAddr".as_ptr().cast())?;
                let process = GetCurrentProcess();
                options(0x2 | 0x4 | 0x200);
                let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.to_path_buf())).unwrap_or_default();
                let beside: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(beside.as_os_str()).chain([0]).collect();
                initialize(process, beside.as_ptr(), 1);
                Some((from as usize, process as usize))
            }
        }))?;
        // SAFETY: the address of `SymFromAddr`, which has this signature.
        Some((unsafe { std::mem::transmute::<usize, FromAddress>(f) }, process))
    }

    /// The function of ours at `address` (the system's symbol library), else
    /// its module and offset.
    pub(crate) fn name(address: usize) -> String {
        let (file, at, ours) = module(address);
        if ours && let Some((from, process)) = symbols() {
            const NAME: usize = 84;
            const ROOM: usize = 512;
            let mut info = [0u64; (NAME + ROOM) / 8 + 1];
            let p = info.as_mut_ptr().cast::<u8>();
            let mut off = 0u64;
            // SAFETY: a buffer of the structure's size and the name's, its
            // size fields set as asked.
            unsafe {
                p.cast::<u32>().write(88);
                p.add(80).cast::<u32>().write(ROOM as u32);
                if from(process as *mut _, address as u64 - 1, &mut off, p) != 0 {
                    let name = std::ffi::CStr::from_ptr(p.add(NAME).cast()).to_string_lossy().into_owned();
                    return name.replace("victory_gpu::", "").replace("victory_hle::", "hle::");
                }
            }
        }
        format!("{}+{at:#x}", file.strip_suffix(".dll").unwrap_or(&file))
    }

    /// Says the stacks that hold the most bytes in big blocks now.
    pub(crate) fn report() {
        if !on() {
            return;
        }
        let mut all: Vec<(usize, usize, usize)> = (0..SITES)
            .filter(|&s| KEYS[s].load(Relaxed) != 0)
            .map(|s| (LIVE[s][0].load(Relaxed), LIVE[s][1].load(Relaxed), s))
            .collect();
        let total: usize = all.iter().map(|a| a.0).sum();
        all.sort_by(|a, b| b.0.cmp(&a.0));
        tracing::info!(
            "big blocks alive by where they were asked for (VICTORY_BIG_SITES): {} MB in all of {} stacks; {} blocks {} MB not noted",
            total >> 20,
            all.len(),
            MISSED[0].load(Relaxed),
            MISSED[1].load(Relaxed) >> 20
        );
        for &(bytes, blocks, s) in all.iter().take(12).filter(|a| a.0 >= 32 << 20) {
            let mut parts = Vec::new();
            for f in &STACKS[s] {
                let f = f.load(Relaxed);
                if f == 0 {
                    break;
                }
                let n = name(f);
                let plain = n.trim_start_matches('<').trim_start_matches("impl$").trim_start_matches(|c: char| c.is_ascii_digit());
                let skipped = ["std::", "core::", "alloc::", "mimalloc", "bigalloc", "copystat"].iter().any(|p| plain.starts_with(p) || n.contains(p));
                if !skipped {
                    parts.push(n);
                }
                if parts.len() == 5 {
                    break;
                }
            }
            tracing::info!("  {} MB in {blocks} blocks: {}", bytes >> 20, parts.join(" < "));
        }
    }
}

#[cfg(windows)]
fn system_alloc(size: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh reservation and commit of our own.
    unsafe { VirtualAlloc(std::ptr::null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE).cast() }
}

#[cfg(windows)]
fn system_free(at: *mut u8) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: a block `system_alloc` made, released whole.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
}

#[cfg(not(windows))]
fn system_alloc(_: usize) -> *mut u8 {
    std::ptr::null_mut()
}

#[cfg(not(windows))]
fn system_free(_: *mut u8) {}

/// The process's allocator in builds without the counting one
/// (`crate::copystat`, diagnostics builds): the system's, with the big
/// blocks asked for directly.
#[cfg(not(feature = "diagnostics"))]
struct Direct;

// SAFETY: blocks go to the system's allocator or to its virtual memory, and
// each comes back to the one it came from (decided by its layout).
#[cfg(not(feature = "diagnostics"))]
unsafe impl GlobalAlloc for Direct {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe { alloc(layout, false) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe { alloc(layout, true) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe { dealloc(at, layout) }
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        unsafe { realloc(at, layout, size) }
    }
}

#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: Direct = Direct;

#[cfg(test)]
mod tests {
    use super::*;

    /// Classes: a quarter of each power of two, never less than asked.
    #[test]
    fn classes_round_up_to_a_quarter_of_their_power_of_two() {
        assert_eq!(class(BIG), BIG);
        assert_eq!(class(BIG + 1), BIG + BIG / 4);
        assert_eq!(class(3 * BIG / 2 + 7), 7 * BIG / 4);
        assert_eq!(class(2 * BIG - 1), 2 * BIG);
        assert_eq!(class(5 * BIG), 5 * BIG);
        for size in [BIG, BIG + 4095, 3 * BIG + 1, 33 * BIG + 5, 1000 * BIG + 3] {
            assert!(class(size) >= size && class(size) <= size + size / 4, "{size}");
        }
    }

    /// A block let go is kept and made again for one of its class, zeroed
    /// when asked; one grown within its class stays where it is.
    #[test]
    fn kept_blocks_come_back_for_their_class() {
        if !keeping() {
            return;
        }
        // SAFETY: layouts of non-zero sizes; each block released with its own.
        unsafe {
            let layout = Layout::from_size_align(3 * BIG + 100, 16).unwrap();
            let at = alloc(layout, false);
            std::ptr::write_bytes(at, 0x5a, layout.size());
            let grown = realloc(at, layout, 3 * BIG + 200);
            assert_eq!(grown, at, "the same class");
            dealloc(grown, Layout::from_size_align(3 * BIG + 200, 16).unwrap());
            let again = alloc(Layout::from_size_align(3 * BIG + 50, 16).unwrap(), true);
            assert!((0..3 * BIG + 50).step_by(4093).all(|i| *again.add(i) == 0), "zeroed");
            dealloc(again, Layout::from_size_align(3 * BIG + 50, 16).unwrap());
        }
    }

    /// Big blocks come zeroed, keep what was written over reallocations
    /// across the threshold either way, and go back to where they came from.
    #[test]
    fn big_blocks_keep_their_bytes_across_the_threshold() {
        // SAFETY: layouts of non-zero sizes; each block released with its own.
        unsafe {
            let small = Layout::from_size_align(4096, 16).unwrap();
            let at = alloc(small, false);
            assert!(!at.is_null());
            std::ptr::write_bytes(at, 0xab, 4096);
            let grown = realloc(at, small, 3 * BIG);
            assert!(!grown.is_null());
            assert!((0..4096).all(|i| *grown.add(i) == 0xab));
            let big = Layout::from_size_align(3 * BIG, 16).unwrap();
            let shrunk = realloc(grown, big, 1000);
            assert!((0..1000).all(|i| *shrunk.add(i) == 0xab));
            dealloc(shrunk, Layout::from_size_align(1000, 16).unwrap());
            let zeroed = alloc(Layout::from_size_align(BIG, 4096).unwrap(), true);
            assert!((0..BIG).step_by(4093).all(|i| *zeroed.add(i) == 0));
            dealloc(zeroed, Layout::from_size_align(BIG, 4096).unwrap());
        }
    }
}
