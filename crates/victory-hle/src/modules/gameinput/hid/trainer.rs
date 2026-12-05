//! LOCAL: an in-game trainer's menu and flight over the pads. A trainer in
//! the process (Mangrove) reads the PlayStation pad over HID itself and
//! raises two named events: `Local\VTrainerMenu` while its menu is open (the
//! pad drives the menu, so the title reads every pad as at rest) and
//! `Local\VTrainerFly` while it flies the player (the left stick, the
//! triggers and the left stick's click are its, not the title's). XInput
//! pads it filters itself (it answers the title's `XInputGetState`); pads
//! read over HID here it cannot, so their readings are filtered here.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use windows_sys::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Threading::{OpenEventW, SYNCHRONIZATION_SYNCHRONIZE, WaitForSingleObject};

use super::super::{LEFT_STICK, PadState};

/// A named event of the trainer's, opened once it exists (looked for at
/// most every 2 s until then).
struct Flag {
    name: &'static str,
    handle: AtomicUsize,
    tried_ms: AtomicU64,
}

static MENU: Flag = Flag::new("Local\\VTrainerMenu");
static FLY: Flag = Flag::new("Local\\VTrainerFly");

impl Flag {
    const fn new(name: &'static str) -> Flag {
        Flag { name, handle: AtomicUsize::new(0), tried_ms: AtomicU64::new(0) }
    }

    fn on(&self) -> bool {
        let mut h = self.handle.load(Ordering::Relaxed);
        if h == 0 {
            static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
            let now = EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 2000;
            if now < self.tried_ms.load(Ordering::Relaxed) + 2000 {
                return false;
            }
            self.tried_ms.store(now, Ordering::Relaxed);
            let wide: Vec<u16> = self.name.encode_utf16().chain(Some(0)).collect();
            // SAFETY: a NUL-terminated name; only opens an event that exists.
            h = unsafe { OpenEventW(SYNCHRONIZATION_SYNCHRONIZE, 0, wide.as_ptr()) } as usize;
            if h == 0 {
                return false;
            }
            self.handle.store(h, Ordering::Relaxed);
            tracing::info!(flag = self.name, "trainer flag found: pads filtered while it is set");
        }
        // SAFETY: an event handle of ours, kept open; a wait of 0 ms.
        unsafe { WaitForSingleObject(h as HANDLE, 0) == WAIT_OBJECT_0 }
    }
}

/// Whether the trainer's menu has the pads.
pub(super) fn menu_open() -> bool {
    MENU.on()
}

/// `pad` as the title sees it while the trainer flies the player.
pub(super) fn flying(mut pad: PadState) -> PadState {
    if FLY.on() {
        pad.left_x = 0.0;
        pad.left_y = 0.0;
        pad.left_trigger = 0.0;
        pad.right_trigger = 0.0;
        pad.buttons &= !LEFT_STICK;
    }
    pad
}
