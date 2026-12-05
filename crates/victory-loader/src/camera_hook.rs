//! The title's per-frame camera viewport builder (`+0x4a247e0`, called from
//! `+0x0a81940` with `(cam_frame, cam_mgr, viewport)`) calls code of ours first
//! (`VICTORY_CAMERA_HOOK`, on unless `0`), enabling the Cheats tab's live
//! Camera FOV slider and Free-Cam mode.
//!
//! What the title does (`game_scarlett_master.exe` 1.0.2.1, image offsets):
//! `+0x4a247e0(cam_frame, cam_mgr, viewport)` takes the active `camFrame`
//! (0x00..0x3f = Right/Forward/Up/SectorPackedPos 4x4 matrix, +0x50 = vertical
//! FOV in degrees, +0x54 = near clip, +0x58 = far clip) and applies it to the
//! render `grcViewport` via `+0x0874e80` / `+0x51d15d0`.
//!
//! The patch: the function's first four instructions (`push r14 ; push rsi ;
//! push rdi ; push rbx`, 5 bytes) become a jump to a trampoline that preserves
//! `rcx`, `rdx`, and `r8`, calls `callback(cam_frame, cam_mgr, viewport)`,
//! runs the displaced prologue, and jumps back to `+5`. When neither FOV
//! override nor Free-Cam is active, the callback performs only atomic reads.

use std::sync::OnceLock;

pub use crate::title_quality::Patched;

/// The function's offset in the image (`FUN_144a247e0`).
pub const CAMERA_AT: usize = 0x4a2_47e0;
/// `push r14 ; push rsi ; push rdi ; push rbx`: the 5 bytes replaced.
pub const PROLOGUE: [u8; 5] = [0x41, 0x56, 0x56, 0x57, 0x53];
/// Its first 16 bytes as compared: prologue, `sub rsp, 48h`,
/// `vmovaps [rsp+30h], xmm6`, start of `mov rsi, r8`.
pub const HEAD: [u8; 16] = [
    0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x48, 0xc5, 0xf8, 0x29, 0x74, 0x24, 0x30, 0x4c,
];

/// `rel32` from the end of an instruction at `end` to `to`.
fn rel(end: usize, to: usize) -> Option<[u8; 4]> {
    Some(i32::try_from(to as i64 - end as i64).ok()?.to_le_bytes())
}

/// Trampoline at `stub`:
/// `push rcx ; push rdx ; push r8 ; sub rsp, 20h ; mov rax, callback ; call rax ;
///  add rsp, 20h ; pop r8 ; pop rdx ; pop rcx`, then [`PROLOGUE`], then `jmp`
/// back to `function + 5`.
///
/// Stack alignment check: at function entry RSP is `8 mod 16`. Three 8-byte
/// pushes make RSP `0 mod 16`, and `sub rsp, 20h` allocates the Win64 shadow
/// space while keeping RSP `0 mod 16` before `call rax`.
fn stub(stub: usize, function: usize, callback: usize) -> Option<Vec<u8>> {
    let mut code = vec![
        0x51, // push rcx
        0x52, // push rdx
        0x41, 0x50, // push r8
        0x48, 0x83, 0xec, 0x20, // sub rsp, 0x20
        0x48, 0xb8, // mov rax, imm64
    ];
    code.extend((callback as u64).to_le_bytes());
    code.extend([
        0xff, 0xd0, // call rax
        0x48, 0x83, 0xc4, 0x20, // add rsp, 0x20
        0x41, 0x58, // pop r8
        0x5a, // pop rdx
        0x59, // pop rcx
    ]);
    code.extend(PROLOGUE);
    code.push(0xe9);
    let end = stub + code.len() + 4;
    code.extend(rel(end, function + PROLOGUE.len())?);
    Some(code)
}

/// Applies the patch to the image of `size` bytes at `base`, the function
/// at `at`: it calls `callback(cam_frame, cam_mgr, viewport)` first.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; `callback` is an
/// `extern "system" fn(*mut u8, usize, usize)` that lives as long as the image
/// and does not unwind.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, at: usize, callback: usize) -> Patched {
    use crate::constant_ring::{matches, write_code};
    // SAFETY: as the caller says.
    match unsafe { matches(base, size, at, &HEAD) } {
        Err(why) => return Patched::Failed(why),
        Ok(false) => return Patched::Differs,
        Ok(true) => {}
    }
    let function = base + at;
    let Some(stub_at) = crate::console_insn::near(function) else {
        return Patched::Failed("no room for code near the title's");
    };
    let (Some(code), Some(to_stub)) = (stub(stub_at, function, callback), rel(function + 5, stub_at)) else {
        return Patched::Failed("out of reach");
    };
    let mut jump = vec![0xe9];
    jump.extend(to_stub);
    // SAFETY: our own fresh code memory, which nothing runs yet; then the
    // function's four whole push instructions (compared above).
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), stub_at as *mut u8, code.len());
        if let Err(why) = write_code(function, &jump) {
            return Patched::Failed(why);
        }
    }
    Patched::Done
}

/// Whether it is asked for (`VICTORY_CAMERA_HOOK`, on unless `0`).
pub fn asked() -> bool {
    std::env::var_os("VICTORY_CAMERA_HOOK").is_none_or(|v| v != "0")
}

static STATE: OnceLock<Result<(), &'static str>> = OnceLock::new();

/// `None`: not asked for; else whether the function calls our code (or why not).
pub fn hooked() -> Option<Result<(), &'static str>> {
    STATE.get().copied()
}

/// Reads the switch and applies the patch if asked, logging the outcome.
///
/// # Safety
/// As [`apply`].
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, callback: usize) {
    if !asked() {
        return;
    }
    // SAFETY: as the caller says.
    let done = unsafe { apply(base, size, CAMERA_AT, callback) };
    let site = format_args!("{CAMERA_AT:#x}");
    let state = match done {
        Patched::Done => {
            tracing::info!(%site, "title camera: camera frame hook active for live FOV & Free-Cam (VICTORY_CAMERA_HOOK)");
            Ok(())
        }
        Patched::Differs => {
            tracing::warn!(%site, "title camera: not patched, bytes differ (another build?)");
            Err("the game's camera frame code is not the one expected (another build?)")
        }
        Patched::Failed(why) => {
            tracing::warn!(%site, why, "title camera: not patched");
            Err(why)
        }
    };
    let _ = STATE.set(state);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_camera_stub_saves_three_args_and_jumps_back() {
        let code = stub(0x1000, 0x5000, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(&code[..10], &[0x51, 0x52, 0x41, 0x50, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8]);
        assert_eq!(u64::from_le_bytes(code[10..18].try_into().unwrap()), 0x1122_3344_5566_7788);
        assert_eq!(&code[28..33], &PROLOGUE);
        let end = 0x1000 + code.len();
        assert_eq!(end as i64 + i64::from(i32::from_le_bytes(code[34..38].try_into().unwrap())), 0x5005);
        assert!(HEAD.starts_with(&PROLOGUE));
    }

    #[cfg(windows)]
    #[test]
    fn the_patched_camera_fn_calls_ours_with_all_three_args() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};
        static A: AtomicUsize = AtomicUsize::new(0);
        static B: AtomicUsize = AtomicUsize::new(0);
        static C: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn ours(frame: *mut u8, mgr: usize, vp: usize) {
            A.store(frame as usize, SeqCst);
            B.store(mgr, SeqCst);
            C.store(vp, SeqCst);
            unsafe {
                *(frame as *mut f32) = 90.0;
            }
        }
        let image = unsafe { VirtualAlloc(std::ptr::null(), 0x4000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as usize;
        assert_ne!(image, 0);
        let at = 0x1000;
        // Fake function: HEAD[0..16], then pop rbx; pop rdi; pop rsi; pop r14; ret
        // (skipping the `sub rsp, 48h` etc. by placing a matching epilogue right after PROLOGUE).
        let mut body = HEAD.to_vec();
        // Replace bytes after PROLOGUE in fake execution? No, matches checks HEAD[..16], so
        // let's have `add rsp, 48h ; pop rbx ; pop rdi ; pop rsi ; pop r14 ; ret` after HEAD!
        // HEAD[15] is `0x4c` (start of `mov rsi, r8` = `4c 89 c6`), so complete it with `89 c6`:
        body.extend([0x89, 0xc6, 0x48, 0x83, 0xc4, 0x48, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3]);
        unsafe { std::ptr::copy_nonoverlapping(body.as_ptr(), (image + at) as *mut u8, body.len()) };
        assert_eq!(unsafe { apply(image, 0x4000, at, ours as *const () as usize) }, Patched::Done);
        let mut fov: f32 = 55.0;
        type Target = unsafe extern "system" fn(*mut u8, usize, usize);
        unsafe {
            let f: Target = std::mem::transmute(image + at);
            f((&mut fov as *mut f32).cast(), 0x2222, 0x3333);
        }
        assert_eq!(A.load(SeqCst), (&fov as *const f32) as usize);
        assert_eq!(B.load(SeqCst), 0x2222);
        assert_eq!(C.load(SeqCst), 0x3333);
        assert_eq!(fov, 90.0);
        unsafe { VirtualFree(image as *mut _, 0, MEM_RELEASE) };
    }
}
