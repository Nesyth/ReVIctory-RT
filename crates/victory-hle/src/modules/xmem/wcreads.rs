//! Census (`VICTORY_WC_READS=1`): who touches the title's write-combined
//! memory, by the first touch of each 4 KiB page after the page is given a
//! one-shot guard (`PAGE_GUARD`): the title's code or ours, reading or
//! writing. The guards are set again every two seconds, and each round is
//! said before that.
//!
//! The question is B's (the title's memory as the card's own: a
//! `GPU_UPLOAD` heap mapped at the title's address, `bar_at` example): the
//! CPU writes such memory at ~20 GB/s and reads it at 6 MB/s, so only memory
//! nobody reads on the CPU can be there. The landing puts all of what
//! shaders write (~21 MB a frame) into write-combined memory.
//!
//! A page the title's code reads is guarded again right after the read
//! (one instruction on, by the trap flag), so every read of the title is
//! counted, not only the first of a page; pages the landing writes
//! (`victory_gpu::set_landed_hook`) are guarded again once written, so a read
//! of what the card wrote is seen even when the landing came first.
//!
//! Caps: the first round 60 s after the first such memory (the title's
//! start), at most 60 rounds; a round of more than 300 000 faults ends the
//! census (the guards are not set again). A kernel call handed a guarded
//! page fails as on a guard page; nothing of the kind is expected of
//! memory the card writes and the title's code reads.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::{NTSTATUS, STATUS_GUARD_PAGE_VIOLATION};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualProtect, VirtualQuery,
};

const PAGE: usize = 4096;
/// Rounds at most, seconds a round, seconds before the first.
const ROUNDS: usize = 60;
const ROUND_SECS: u64 = 2;
const FIRST_AFTER_SECS: u64 = 60;
/// Faults in one round that end the census.
const MAX_FAULTS: u64 = 300_000;
/// Title reads in one round past which pages are no longer guarded again
/// after a read (counted from then on by first touch only).
const MAX_REARMS: u64 = 400_000;
/// The trap flag.
const TRAP: u32 = 0x100;
const STATUS_SINGLE_STEP: NTSTATUS = 0x8000_0004_u32 as NTSTATUS;

thread_local! {
    /// The page this thread's last read of the title faulted on, to be
    /// guarded again once the read is done (0: none).
    static PENDING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Reads of the title counted this round, all of them (with the guard set
/// again after each), and guards set again by the landing.
static TITLE_READS: AtomicU64 = AtomicU64::new(0);
static LANDED_REARMS: AtomicU64 = AtomicU64::new(0);
static LANDED_PAGES: AtomicU64 = AtomicU64::new(0);
/// Whether the census is running (guards are being set).
static RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Who touched a page first: nobody, the title reading, the title writing,
/// ours reading, ours writing.
const KINDS: [&str; 5] = ["untouched", "title read", "title write", "ours read", "ours write"];

/// Whether the census is asked for (`VICTORY_WC_READS=1`, or `2`: our
/// reads named by their callers, and no guard set again after reads or
/// landings).
pub(super) fn on() -> bool {
    level() > 0
}

fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_WC_READS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Callers of our reads (level 2): chains of return addresses, a fixed
/// table so the handler neither locks nor allocates.
const DEPTH: usize = 7;
struct Chains {
    keys: [AtomicU64; 64],
    frames: [[AtomicUsize; DEPTH]; 64],
    counts: [AtomicU64; 64],
    lost: AtomicU64,
}

static CHAINS: Chains = Chains {
    keys: [const { AtomicU64::new(0) }; 64],
    frames: [const { [const { AtomicUsize::new(0) }; DEPTH] }; 64],
    counts: [const { AtomicU64::new(0) }; 64],
    lost: AtomicU64::new(0),
};

/// The return addresses above the faulting instruction, by the system's
/// unwinder (a function without unwind data is a leaf: its return address
/// is at the stack pointer).
fn chain(context: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> [usize; DEPTH] {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER};
    let mut c = *context;
    let mut out = [0usize; DEPTH];
    for slot in out.iter_mut() {
        let mut base = 0u64;
        // SAFETY: looks up the unwind data of a code address.
        let entry = unsafe { RtlLookupFunctionEntry(c.Rip, &mut base, std::ptr::null_mut()) };
        if entry.is_null() {
            if c.Rsp == 0 {
                break;
            }
            // SAFETY: the stack of a thread stopped in this handler.
            c.Rip = unsafe { (c.Rsp as *const u64).read() };
            c.Rsp += 8;
        } else {
            let mut data = std::ptr::null_mut();
            let mut frame = 0u64;
            // SAFETY: the unwind data just looked up, a context to unwind.
            unsafe {
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, c.Rip, entry, &mut c, &mut data, &mut frame, std::ptr::null_mut())
            };
        }
        if c.Rip == 0 {
            break;
        }
        *slot = c.Rip as usize;
    }
    out
}

fn note_chain(frames: [usize; DEPTH]) {
    let mut key = 0xcbf2_9ce4_8422_2325u64;
    for f in frames {
        key = (key ^ f as u64).wrapping_mul(0x100_0000_01b3);
    }
    let key = key | 1;
    let mut i = (key >> 58) as usize;
    for _ in 0..64 {
        let k = CHAINS.keys[i].load(Ordering::Relaxed);
        if k == key {
            CHAINS.counts[i].fetch_add(1, Ordering::Relaxed);
            return;
        }
        if k == 0 && CHAINS.keys[i].compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            for (s, f) in CHAINS.frames[i].iter().zip(frames) {
                s.store(f, Ordering::Relaxed);
            }
            CHAINS.counts[i].fetch_add(1, Ordering::Relaxed);
            return;
        }
        i = (i + 1) & 63;
    }
    CHAINS.lost.fetch_add(1, Ordering::Relaxed);
}

/// Write-combined title memory, as the title asked for it (until the first
/// round: what comes later is not looked at).
static ASKED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

struct Range {
    start: usize,
    len: usize,
    /// Per page: the index in [`KINDS`] of its first touch this round.
    kinds: Box<[AtomicU8]>,
}

/// The ranges looked at, fixed at the first round (the handler reads them
/// without a lock).
static ARMED: OnceLock<Vec<Range>> = OnceLock::new();
static FAULTS: AtomicU64 = AtomicU64::new(0);

/// Code addresses (title offsets, or ours as they are) and how often they
/// touched first, per kind but "untouched": a table of fixed size, so the
/// handler neither locks nor allocates.
struct Top {
    keys: [AtomicUsize; 64],
    counts: [AtomicU64; 64],
    lost: AtomicU64,
}

impl Top {
    const fn new() -> Self {
        Self {
            keys: [const { AtomicUsize::new(0) }; 64],
            counts: [const { AtomicU64::new(0) }; 64],
            lost: AtomicU64::new(0),
        }
    }

    fn note(&self, key: usize) {
        let key = key.wrapping_add(1);
        let mut i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) & 63;
        for _ in 0..64 {
            let k = self.keys[i].load(Ordering::Relaxed);
            if k == key {
                self.counts[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
            if k == 0 {
                match self.keys[i].compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        self.counts[i].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Err(other) if other == key => {
                        self.counts[i].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Err(_) => {}
                }
            }
            i = (i + 1) & 63;
        }
        self.lost.fetch_add(1, Ordering::Relaxed);
    }

    /// The most frequent, and clears the table.
    fn take(&self, n: usize) -> (Vec<(usize, u64)>, u64) {
        let mut all: Vec<(usize, u64)> = (0..64)
            .filter_map(|i| {
                let k = self.keys[i].swap(0, Ordering::Relaxed);
                let c = self.counts[i].swap(0, Ordering::Relaxed);
                (k != 0).then(|| (k - 1, c))
            })
            .collect();
        all.sort_by(|a, b| b.1.cmp(&a.1));
        all.truncate(n);
        (all, self.lost.swap(0, Ordering::Relaxed))
    }
}

static TOPS: [Top; 4] = [Top::new(), Top::new(), Top::new(), Top::new()];

/// The title's image: base and size.
fn image() -> Option<(usize, usize)> {
    static IMAGE: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    *IMAGE.get_or_init(|| {
        let base = crate::runtime::main_image()?;
        // SAFETY: a mapped PE image: its DOS header's offset of the NT
        // headers, and the optional header's `SizeOfImage` (0x50 into them).
        let size = unsafe {
            let nt = base + (base as *const u8).add(0x3c).cast::<u32>().read_unaligned() as usize;
            (nt as *const u8).add(0x50).cast::<u32>().read_unaligned() as usize
        };
        Some((base, size))
    })
}

/// The title asked for write-combined memory at `[at, at + size)`: noted,
/// and the census started with the first.
pub(super) fn asked(at: usize, size: usize) {
    if !on() || ARMED.get().is_some() {
        return;
    }
    let first = {
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        asked.push((at, size));
        asked.len() == 1
    };
    if first {
        let _ = image();
        std::thread::Builder::new().name("wc reads census".into()).spawn(run).ok();
    }
}

/// Guards the page at `page` again, with the protection it has.
fn guard_page(page: usize, len: usize) -> bool {
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(page as *const c_void, &mut m, size_of_val(&m)) } == 0
        || m.State != MEM_COMMIT
        || m.Type != MEM_PRIVATE
        || m.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0
        || m.Protect == 0
    {
        return false;
    }
    let len = len.min(m.BaseAddress as usize + m.RegionSize - page);
    let mut old = 0;
    // SAFETY: committed private title memory, its own protection kept, a guard added.
    unsafe { VirtualProtect(page as *const c_void, len, m.Protect | PAGE_GUARD, &mut old) != 0 }
}

/// The landing wrote `[at, at + len)` (page lines): guarded again.
fn landed(at: usize, len: usize) {
    if !RUNNING.load(Ordering::Relaxed) {
        return;
    }
    let Some(ranges) = ARMED.get() else {
        return;
    };
    if !ranges.iter().any(|g| at >= g.start && at + len <= g.start + g.len) {
        return;
    }
    let mut a = at;
    while a < at + len {
        // Region by region (one protection each).
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(a as *const c_void, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let end = (m.BaseAddress as usize + m.RegionSize).min(at + len);
        if guard_page(a, end - a) {
            LANDED_REARMS.fetch_add(1, Ordering::Relaxed);
            LANDED_PAGES.fetch_add(((end - a) / PAGE) as u64, Ordering::Relaxed);
        }
        a = end;
    }
}

unsafe extern "system" fn on_guard(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes the exception being dispatched.
    let r = unsafe { &*(*info).ExceptionRecord };
    if r.ExceptionCode == STATUS_SINGLE_STEP {
        let page = PENDING.with(|p| p.replace(0));
        if page == 0 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        guard_page(page, PAGE);
        // SAFETY: the context the system passes, to go on from.
        unsafe { (*(*info).ContextRecord).EFlags &= !TRAP };
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if r.ExceptionCode != STATUS_GUARD_PAGE_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    let Some(ranges) = ARMED.get() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let Some(range) = ranges.iter().find(|g| at >= g.start && at < g.start + g.len) else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    let pc = r.ExceptionAddress as usize;
    let write = r.ExceptionInformation[0] == 1;
    let title = image().and_then(|(base, size)| (base..base + size).contains(&pc).then(|| pc - base));
    let kind = match (title.is_some(), write) {
        (true, false) => 1,
        (true, true) => 2,
        (false, false) => 3,
        (false, true) => 4,
    };
    range.kinds[(at - range.start) / PAGE].store(kind, Ordering::Relaxed);
    FAULTS.fetch_add(1, Ordering::Relaxed);
    TOPS[kind as usize - 1].note(title.unwrap_or(pc));
    if kind == 3 && level() == 2 {
        // SAFETY: the context the system passes.
        note_chain(chain(unsafe { &*(*info).ContextRecord }));
    }
    // A read of the title: the guard again once it is done (one step on).
    if kind == 1 && level() == 1 && RUNNING.load(Ordering::Relaxed) && TITLE_READS.fetch_add(1, Ordering::Relaxed) < MAX_REARMS {
        PENDING.with(|p| p.set(at & !(PAGE - 1)));
        // SAFETY: the context the system passes, to go on from.
        unsafe { (*(*info).ContextRecord).EFlags |= TRAP };
    }
    // The system took the guard off the page: the access goes through now.
    EXCEPTION_CONTINUE_EXECUTION
}

/// Sets the one-shot guard on every committed private page of `range`.
/// Returns pages guarded, regions refused and the last refusal's error and
/// pages (memory opened in place as a host heap refuses: error 87).
fn arm(range: &Range) -> (usize, usize, (u32, usize)) {
    let (mut pages, mut refused, mut why) = (0, 0, (0, 0));
    let mut a = range.start;
    let end = range.start + range.len;
    while a < end {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(a as *const c_void, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        let r_end = (m.BaseAddress as usize + m.RegionSize).min(end);
        let r_start = (m.BaseAddress as usize).max(a);
        if m.State == MEM_COMMIT
            && m.Type == MEM_PRIVATE
            && m.Protect & (PAGE_GUARD | PAGE_NOACCESS) == 0
            && m.Protect != 0
        {
            let mut old = 0;
            // SAFETY: committed private title memory, its own protection kept, a guard added.
            if unsafe { VirtualProtect(r_start as *const c_void, r_end - r_start, m.Protect | PAGE_GUARD, &mut old) } != 0
            {
                pages += (r_end - r_start) / PAGE;
            } else {
                refused += 1;
                // SAFETY: no other call between.
                why = (unsafe { windows_sys::Win32::Foundation::GetLastError() }, (r_end - r_start) / PAGE);
            }
        }
        a = r_end;
    }
    (pages, refused, why)
}

/// Runs of pages of one kind, longest first: start offset, pages.
fn runs(range: &Range, kind: u8) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    let n = range.kinds.len();
    while i < n {
        if range.kinds[i].load(Ordering::Relaxed) != kind {
            i += 1;
            continue;
        }
        let s = i;
        while i < n && range.kinds[i].load(Ordering::Relaxed) == kind {
            i += 1;
        }
        out.push((s * PAGE, i - s));
    }
    out.sort_by(|a, b| b.1.cmp(&a.1));
    out
}

/// "module+offset" for a code address of ours.
fn ours(pc: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut h = std::ptr::null_mut();
    // SAFETY: an address asked about, a valid out pointer.
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            pc as *const u16,
            &mut h,
        )
    };
    if ok == 0 {
        return format!("{pc:#x}");
    }
    let mut name = [0u16; 260];
    // SAFETY: a module handle and a buffer of its length.
    let n = unsafe { GetModuleFileNameW(h, name.as_mut_ptr(), name.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&name[..n]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_string();
    format!("{file}+{:#x} ({pc:#x})", pc - h as usize)
}

fn say(round: usize, ranges: &[Range], armed: usize, refused: usize, why: (u32, usize), faults: u64) {
    let mut counts = [0usize; 5];
    for g in ranges {
        for k in g.kinds.iter() {
            counts[k.load(Ordering::Relaxed) as usize] += 1;
        }
    }
    let mb = |pages: usize| pages as f64 * PAGE as f64 / (1 << 20) as f64;
    let by_kind: Vec<String> =
        (0..5).map(|k| format!("{} {} pages ({:.1} MB)", KINDS[k], counts[k], mb(counts[k]))).collect();
    let mut text = format!(
        "write-combined title memory, round {round} ({ROUND_SECS} s): {armed} pages guarded ({refused} regions refused, \
         the last with error {} over {} pages), {faults} faults; title reads, every one: {}; guarded again after \
         landings: {} spans, {} pages; first touch: {}",
        why.0,
        why.1,
        TITLE_READS.swap(0, Ordering::Relaxed),
        LANDED_REARMS.swap(0, Ordering::Relaxed),
        LANDED_PAGES.swap(0, Ordering::Relaxed),
        by_kind.join(", ")
    );
    for (kind, many) in [(1u8, 16usize), (3, 8), (2, 4)] {
        for g in ranges {
            let r = runs(g, kind);
            if r.is_empty() {
                continue;
            }
            let shown: Vec<String> = r
                .iter()
                .take(many)
                .map(|&(off, n)| format!("{:#x}+{} KB", g.start + off, n * PAGE / 1024))
                .collect();
            text += &format!("; {} runs in {:#x}: {} ({})", KINDS[kind as usize], g.start, r.len(), shown.join(" "));
        }
    }
    for (i, top) in TOPS.iter().enumerate() {
        let (best, lost) = top.take(8);
        if best.is_empty() {
            continue;
        }
        let shown: Vec<String> = best
            .iter()
            .map(|&(k, c)| if i < 2 { format!("title+{k:#x} x{c}") } else { format!("{} x{c}", ours(k)) })
            .collect();
        text += &format!("; code of the {}: {}{}", KINDS[i + 1], shown.join(", "), if lost > 0 {
            format!(" (+{lost} not kept)")
        } else {
            String::new()
        });
    }
    if level() == 2 {
        let mut all: Vec<(u64, [usize; DEPTH])> = (0..64)
            .filter_map(|i| {
                let k = CHAINS.keys[i].swap(0, Ordering::Relaxed);
                let c = CHAINS.counts[i].swap(0, Ordering::Relaxed);
                let f = CHAINS.frames[i].each_ref().map(|s| s.swap(0, Ordering::Relaxed));
                (k != 0).then_some((c, f))
            })
            .collect();
        all.sort_by(|a, b| b.0.cmp(&a.0));
        let shown: Vec<String> = all
            .iter()
            .take(12)
            .map(|(c, f)| {
                let names: Vec<String> = f.iter().filter(|&&a| a != 0).map(|&a| ours(a)).collect();
                format!("x{c} [{}]", names.join(" < "))
            })
            .collect();
        text += &format!(
            "; callers of our reads ({} not kept): {}",
            CHAINS.lost.swap(0, Ordering::Relaxed),
            shown.join(" | ")
        );
    }
    tracing::info!("{text}");
}

fn run() {
    std::thread::sleep(std::time::Duration::from_secs(FIRST_AFTER_SECS));
    let asked = ASKED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let ranges: Vec<Range> = asked
        .iter()
        .map(|&(start, len)| Range { start, len, kinds: (0..len / PAGE).map(|_| AtomicU8::new(0)).collect() })
        .collect();
    let total: usize = asked.iter().map(|r| r.1).sum();
    tracing::info!(
        ranges = asked.len(),
        mb = total >> 20,
        "write-combined title memory census (VICTORY_WC_READS=1): {ROUNDS} rounds of {ROUND_SECS} s"
    );
    if ARMED.set(ranges).is_err() {
        return;
    }
    let ranges = ARMED.get().expect("set above");
    // SAFETY: the handler touches only the census' own state.
    unsafe { AddVectoredExceptionHandler(1, Some(on_guard)) };
    if level() == 1 {
        victory_gpu::set_landed_hook(landed);
    }
    RUNNING.store(true, Ordering::Relaxed);
    for round in 1..=ROUNDS {
        for g in ranges {
            for k in g.kinds.iter() {
                k.store(0, Ordering::Relaxed);
            }
        }
        FAULTS.store(0, Ordering::Relaxed);
        let (mut armed, mut refused, mut why) = (0, 0, (0, 0));
        for g in ranges {
            let (a, r, w) = arm(g);
            armed += a;
            refused += r;
            if r > 0 {
                why = w;
            }
        }
        std::thread::sleep(std::time::Duration::from_secs(ROUND_SECS));
        let faults = FAULTS.load(Ordering::Relaxed);
        say(round, ranges, armed, refused, why, faults);
        if faults > MAX_FAULTS {
            RUNNING.store(false, Ordering::Relaxed);
            tracing::warn!(faults, "write-combined title memory census: too many faults in a round, ended");
            return;
        }
    }
    RUNNING.store(false, Ordering::Relaxed);
    tracing::info!("write-combined title memory census: done");
}
