//! Force-disables the title's RAGE / ROS telemetry pipeline, encrypted offline
//! cache (`telemetrycache.dat`), and Breakpad/Backtrace crash minidump HTTP
//! uploader (`VICTORY_DISABLE_TELEMETRY`, on unless `0`).
//!
//! ReVIctory's HLE network layer (`victory-hle::modules::net`) already blocks
//! all non-loopback egress, so no telemetry can leave the host. Patching out
//! the title's telemetry entry points goes further by eliminating the runtime
//! collection, serialization, pre-init heap queueing, 2 MiB `telemetrycache.dat`
//! allocation/disk writes, and Breakpad HTTP upload attempts altogether.
//!
//! Patch sites in `game_scarlett_master.exe` (1.0.2.1, image RVAs):
//!
//! 1. **`CNetworkTelemetry::AppendMetric` (`+0x0bb9650`)**: `ret` (`0xc3`).
//!    Short-circuits all 54 compiled C++ gameplay metric callers (`MOVE_OVER`,
//!    `CONTROLLER_STATE`, `CAMERA_ACTION`, `UI_NAV`, `SETTINGS_ACTION`, etc.).
//! 2. **`rlTelemetry::AppendMetric` (`+0x0bb9680`)**: `xor eax, eax ; ret`
//!    (`31 c0 c3`). Short-circuits all remaining submission paths including
//!    dynamic script `METRIC_JIT` calls, `NAT_INFO`, `HTTP_REQUEST`,
//!    `RELAY_PRESENCE`, and `NET_LOG`, and prevents the pre-init 100-entry
//!    pending metric linked list from allocating. None of its callers inspect
//!    the return value or transfer heap ownership.
//! 3. **`rlTelemetry::IsEnabled` (`+0x3da9300`)**: `xor eax, eax ; ret`
//!    (`31 c0 c3`). Permanently disables the RAGE telemetry engine, stopping
//!    `AppendMetricInternal` (`+0x3da9250`), synchronous `SubmitMetricSync` /
//!    `Telemetry.asmx/SubmitManyCompressed` (`+0x3dd7670`, used by
//!    `CRASH_REPORT`), and remote config re-enablement.
//! 4. **`rlTelemetryCache::CreateFile` (`+0x1dec9c0`)**: `ret` (`0xc3`).
//!    Skips the 2 MiB buffer allocation and `telemetrycache.dat` creation/write
//!    during telemetry init, while allowing the caller (`+0x5bf0960`) to finish
//!    zero-initializing the 256-entry cache metadata table.
//! 5. **`rlTelemetryCache::IsEnabled` (`+0x3dac4e0`)**: `xor eax, eax ; ret`
//!    (`31 c0 c3`). Ensures the encrypted chunk writer (`+0x3dac080`) returns
//!    immediately before hashing, AES-encrypting, or writing to disk.
//! 6. **Breakpad / Backtrace HTTP minidump uploader (`+0x2214040`)**:
//!    `mov byte ptr [rcx], 0 ; xor eax, eax ; ret` (`c6 01 00 31 c0 c3`).
//!    Zeroes `*outAttempted` and returns `false` without decoding the Backtrace
//!    URL/token or calling `HTTPUpload::SendRequest`. ReVIctory's own local
//!    crash reporter (`crashes.log` and `dumps/`) is unaffected.
//!
//! All 16 prologue bytes at every site are verified before patching so another
//! build of the title is left untouched and logged.

pub use crate::title_quality::Patched;

/// One verified code patch site inside the title image.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub name: &'static str,
    pub rva: usize,
    pub expected: [u8; 16],
    pub replacement: &'static [u8],
}

/// All telemetry and crash-upload disable sites for `game_scarlett_master.exe`
/// (1.0.2.1).
pub const SITES: [Site; 6] = [
    Site {
        name: "CNetworkTelemetry::AppendMetric",
        rva: 0x0bb9_650,
        // cmp qword ptr [rip+...], 0 ; jne +2 ; ret ; int3
        expected: [
            0x48, 0x83, 0x3d, 0x40, 0xb7, 0x26, 0x09, 0x00, 0x0f, 0x85, 0x02, 0x00, 0x00, 0x00,
            0xc3, 0xcc,
        ],
        // ret
        replacement: &[0xc3],
    },
    Site {
        name: "rlTelemetry::AppendMetric",
        rva: 0x0bb9_680,
        // push r15 ; push r14 ; push r12 ; push rsi ; push rdi ; push rbx ; sub rsp, 0x48 ; mov rax, [rdx]
        expected: [
            0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x48, 0x48,
            0x8b, 0x02,
        ],
        // xor eax, eax ; ret
        replacement: &[0x31, 0xc0, 0xc3],
    },
    Site {
        name: "rlTelemetry::IsEnabled",
        rva: 0x3da9_300,
        // cmp dword ptr [rip+...], 0 ; setne al ; and al, [rip+...]
        expected: [
            0x83, 0x3d, 0xc1, 0x89, 0xae, 0x05, 0x00, 0x0f, 0x95, 0xc0, 0x22, 0x05, 0x38, 0x8a,
            0xae, 0x05,
        ],
        // xor eax, eax ; ret
        replacement: &[0x31, 0xc0, 0xc3],
    },
    Site {
        name: "rlTelemetryCache::CreateFile",
        rva: 0x1dec_9c0,
        // push rsi ; push rdi ; sub rsp, 0x148 ; vxorps xmm0, xmm0, xmm0 ; mov ecx, 0x200000
        expected: [
            0x56, 0x57, 0x48, 0x81, 0xec, 0x48, 0x01, 0x00, 0x00, 0xc5, 0xf8, 0x57, 0xc0, 0xb9,
            0x00, 0x00,
        ],
        // ret
        replacement: &[0xc3],
    },
    Site {
        name: "rlTelemetryCache::IsEnabled",
        rva: 0x3dac_4e0,
        // cmp dword ptr [rip+...], 0 ; setne al ; and al, [rip+...]
        expected: [
            0x83, 0x3d, 0xb1, 0x12, 0xb0, 0x05, 0x00, 0x0f, 0x95, 0xc0, 0x22, 0x05, 0x00, 0x14,
            0xb0, 0x05,
        ],
        // xor eax, eax ; ret
        replacement: &[0x31, 0xc0, 0xc3],
    },
    Site {
        name: "Breakpad::UploadMinidump",
        rva: 0x2214_040,
        // push rbp ; push r15 ; push r14 ; push r13 ; push r12 ; push rsi ; push rdi ; push rbx ; sub rsp, ...
        expected: [
            0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x81,
            0xec, 0x38,
        ],
        // mov byte ptr [rcx], 0 ; xor eax, eax ; ret
        replacement: &[0xc6, 0x01, 0x00, 0x31, 0xc0, 0xc3],
    },
];

/// Whether `VICTORY_DISABLE_TELEMETRY` asks to patch telemetry out (on by
/// default; `0`, `off`, or `false` leaves the title untouched).
pub fn asked() -> bool {
    parse(std::env::var("VICTORY_DISABLE_TELEMETRY").ok().as_deref())
}

pub fn parse(set: Option<&str>) -> bool {
    !matches!(
        set.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false")
    )
}

/// Checks `image` (`size` bytes at `base`) and patches all six telemetry and
/// crash-upload sites whose 16-byte prologues match [`SITES`].
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize) -> Patched {
    let mut patched = 0usize;
    let mut differs = 0usize;
    let mut failed = None;

    for site in &SITES {
        // SAFETY: caller's contract.
        match unsafe { apply_site(base, size, site) } {
            Patched::Done => patched += 1,
            Patched::Differs => differs += 1,
            Patched::Failed(why) => {
                if failed.is_none() {
                    failed = Some(why);
                }
            }
        }
    }

    if patched == SITES.len() {
        tracing::info!(
            sites = patched,
            "telemetry disabled: patched submission, offline cache, and crash uploader"
        );
        Patched::Done
    } else if let Some(why) = failed {
        tracing::warn!(
            patched,
            total = SITES.len(),
            why,
            "telemetry disable: partial or failed patch"
        );
        Patched::Failed(why)
    } else {
        tracing::warn!(
            patched,
            differs,
            total = SITES.len(),
            "telemetry disable: some or all sites did not match expected bytes (another build?)"
        );
        Patched::Differs
    }
}

#[cfg(windows)]
unsafe fn apply_site(base: usize, size: usize, site: &Site) -> Patched {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    debug_assert!(site.replacement.len() <= site.expected.len());
    if site
        .rva
        .checked_add(site.expected.len())
        .is_none_or(|end| end > size)
    {
        tracing::warn!(
            site = site.name,
            rva = %format_args!("{:#x}", site.rva),
            "telemetry disable: outside the image"
        );
        return Patched::Failed("outside the image");
    }

    let at = base + site.rva;
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts(at as *const u8, site.expected.len()) };
    if there != site.expected {
        tracing::warn!(
            site = site.name,
            rva = %format_args!("{:#x}", site.rva),
            "telemetry disable: bytes differ from expected"
        );
        return Patched::Differs;
    }

    let len = site.replacement.len();
    let mut old = 0;
    // SAFETY: verified instruction bytes inside the mapped image, made writable
    // for this write and restored before any title code runs.
    unsafe {
        if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Patched::Failed("Windows would not make it writable");
        }
        std::ptr::copy_nonoverlapping(site.replacement.as_ptr(), at as *mut u8, len);
        VirtualProtect(at as *const _, len, old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
    }

    tracing::debug!(
        site = site.name,
        rva = %format_args!("{:#x}", site.rva),
        bytes = len,
        "telemetry disable: patched site"
    );
    Patched::Done
}

/// Applies the telemetry disable patches unless `VICTORY_DISABLE_TELEMETRY=0`.
///
/// # Safety
/// Same as [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) -> Option<Patched> {
    if !asked() {
        tracing::info!("telemetry disable: skipped (VICTORY_DISABLE_TELEMETRY=0)");
        return None;
    }
    // SAFETY: caller's contract.
    Some(unsafe { apply(base, size) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsing_defaults_on() {
        assert!(parse(None));
        assert!(parse(Some("")));
        assert!(parse(Some("1")));
        assert!(parse(Some("on")));
        assert!(parse(Some("true")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(!parse(Some(" FALSE ")));
    }

    #[cfg(windows)]
    #[test]
    fn patches_each_site_and_verifies_bytes() {
        for site in &SITES {
            let mut buf = [0x90u8; 64];
            let local = Site {
                rva: 16,
                ..*site
            };
            buf[16..32].copy_from_slice(&site.expected);

            // Out-of-bounds image is rejected cleanly.
            assert_eq!(
                unsafe { apply_site(buf.as_ptr() as usize, 16, &local) },
                Patched::Failed("outside the image")
            );

            // Matching bytes are patched.
            assert_eq!(
                unsafe { apply_site(buf.as_ptr() as usize, buf.len(), &local) },
                Patched::Done
            );

            let mut want = site.expected;
            want[..site.replacement.len()].copy_from_slice(site.replacement);
            assert_eq!(&buf[16..32], &want);

            // Re-applying sees patched bytes != expected and leaves untouched.
            assert_eq!(
                unsafe { apply_site(buf.as_ptr() as usize, buf.len(), &local) },
                Patched::Differs
            );
            assert_eq!(&buf[16..32], &want);
        }
    }
}
