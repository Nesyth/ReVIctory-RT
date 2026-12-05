//! The title's pad effects. The title hands its pad a list of effect objects;
//! the Xbox pad acts on rumble only and skips the rest, which the PS5 build of
//! the same title turns into light bar colours and adaptive trigger effects.
//! With `VICTORY_DUALSENSE=1` those are shown on a DualSense
//! ([`crate::dualsense`]); `VICTORY_DUALSHOCK=1` shows the light bar on a
//! DualShock 4. `VICTORY_PAD_EFFECTS_LOG=1` logs each kind of effect seen.
//!
//! The pad's handler is slot 7 of its class's table of methods; the hook
//! replaces that entry and calls the original (for rumble) after reading the
//! list. An effect object: its table, then the target (u32 at +8: 0/1 the
//! motors, 2 L2, 3 R2, 4 the light bar) and its values from +16; its kind is
//! what the table's second entry returns. The kinds and their values are the
//! PS5 handler's (sub_1685C30 in its build).

use crate::dualsense::{self, LIGHT_BAR_DEFAULT, Output, Trigger};

use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// The table entry (title offset) and the handler it holds in this build.
const SLOT: usize = 0x65f_1cf0;
const HANDLER: usize = 0xc1_6250;

/// The handler's list argument: the effects and their count.
#[repr(C)]
struct EffectList {
    items: *const *const u8,
    count: u32,
}

type Handler = extern "system" fn(usize, *const EffectList);
type EffectKind = extern "system" fn(*const u8) -> i32;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static SEEN: Mutex<Option<HashSet<(i32, [u8; 24])>>> = Mutex::new(None);
static LOG: AtomicBool = AtomicBool::new(false);
static SHOW: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Output> = Mutex::new(Output {
    triggers: [None, None],
    light_bar: None,
});

/// Applies the effect of `kind` with `fields` (the object from +8) to `state`.
fn apply(state: &mut Output, kind: i32, fields: &[u8; 24]) {
    let target = u32::from_le_bytes(fields[..4].try_into().unwrap());
    let v = &fields[8..];
    let trigger = match target {
        2 => Some(0),
        3 => Some(1),
        _ => None,
    };
    let effect = match kind {
        1 if target == 4 => {
            state.light_bar = Some([v[0], v[1], v[2]]);
            return;
        }
        2 if target == 4 => {
            state.light_bar = Some(LIGHT_BAR_DEFAULT);
            return;
        }
        2 => Trigger::Off,
        3 => Trigger::Feedback {
            position: v[0],
            strength: v[1],
        },
        4 => Trigger::Weapon {
            start: v[0],
            end: v[1],
            strength: v[2],
        },
        5 => Trigger::Vibration {
            position: v[0],
            amplitude: v[1],
            frequency: v[2],
        },
        7 => Trigger::MultiFeedback(v[..10].try_into().unwrap()),
        8 => Trigger::Slope {
            start: v[0],
            end: v[1],
            start_strength: v[2],
            end_strength: v[3],
        },
        9 => Trigger::MultiVibration {
            frequency: v[0],
            amplitudes: v[1..11].try_into().unwrap(),
        },
        _ => return,
    };
    if let Some(i) = trigger {
        state.triggers[i] = Some(effect);
    }
}

extern "system" fn hook(pad: usize, list: *const EffectList) {
    // SAFETY: the title passes its effect list; each item is an object whose
    // table's second entry returns its kind (as the title's handler calls it),
    // followed by at least 24 bytes of fields.
    unsafe {
        #[cfg(windows)]
        crate::vehicle_notch::set_pad(pad);
        if !list.is_null() {
            let list = &*list;
            let show = SHOW.load(Ordering::Relaxed);
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let before = state.triggers;
            for i in 0..list.count as usize {
                let effect = *list.items.add(i);
                if effect.is_null() {
                    continue;
                }
                let table = *(effect as *const *const usize);
                let kind: EffectKind = std::mem::transmute(*table.add(1));
                let kind = kind(effect);
                let mut fields = [0u8; 24];
                std::ptr::copy_nonoverlapping(effect.add(8), fields.as_mut_ptr(), 24);
                apply(&mut state, kind, &fields);
                if !LOG.load(Ordering::Relaxed) {
                    continue;
                }
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if seen.get_or_insert_with(HashSet::new).insert((kind, fields)) {
                    tracing::info!(
                        kind,
                        table = format_args!("{:#x}", table as usize),
                        fields = format_args!("{fields:02x?}"),
                        "pad effect"
                    );
                }
            }
            if LOG.load(Ordering::Relaxed) {
                for (i, name) in ["L2", "R2"].iter().enumerate() {
                    if state.triggers[i] != before[i] {
                        tracing::info!(trigger = name, effect = ?state.triggers[i], "pad effect: trigger changed");
                    }
                }
            }
            if show {
                dualsense::show(*state);
            }
        }
        let original: Handler = std::mem::transmute(ORIGINAL.load(Ordering::Acquire));
        original(pad, list);
    }
}

/// Hooks the pad's effect handler when `VICTORY_PAD_EFFECTS_LOG` asks for it.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and nothing of it runs yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let on = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
    LOG.store(on("VICTORY_PAD_EFFECTS_LOG"), Ordering::Relaxed);
    let dualsense_on = on("VICTORY_DUALSENSE");
    SHOW.store(
        dualsense_on || on("VICTORY_DUALSHOCK"),
        Ordering::Relaxed,
    );
    if !LOG.load(Ordering::Relaxed) && !SHOW.load(Ordering::Relaxed) {
        return;
    }
    if SLOT + 8 > size {
        return;
    }
    let at = (base + SLOT) as *mut usize;
    // SAFETY: inside the mapped image (checked above); nothing runs yet.
    unsafe {
        if *at != base + HANDLER {
            tracing::warn!(
                "pad effects: not hooked, the table entry is not the expected handler (another build?)"
            );
            return;
        }
        ORIGINAL.store(*at, Ordering::Release);
        let mut old = 0;
        if VirtualProtect(at as *const _, 8, PAGE_READWRITE, &mut old) == 0 {
            tracing::warn!("pad effects: not hooked, the table would not become writable");
            return;
        }
        *at = hook as *const () as usize;
        VirtualProtect(at as *const _, 8, old, &mut old);
    }
    if SHOW.load(Ordering::Relaxed) {
        dualsense::start();
    }
    if dualsense_on {
        // SAFETY: as for this function.
        unsafe { crate::vehicle_notch::install(base, size, LOG.load(Ordering::Relaxed)) };
        // SAFETY: as for this function.
        unsafe { crate::ps5_rumble::install(base, size) };
    }
    tracing::info!(
        sony_pad = SHOW.load(Ordering::Relaxed),
        log = LOG.load(Ordering::Relaxed),
        "pad effects: the pad's effect handler is hooked (VICTORY_DUALSENSE, VICTORY_DUALSHOCK, VICTORY_PAD_EFFECTS_LOG)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(bytes: &[u8]) -> [u8; 24] {
        let mut f = [0u8; 24];
        f[..bytes.len()].copy_from_slice(bytes);
        f
    }

    // Objects as the title made them in play (logged with VICTORY_PAD_EFFECTS_LOG).
    #[test]
    fn effects_from_play() {
        let mut s = Output::default();
        // Police lights: blue, then red.
        apply(&mut s, 1, &fields(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0]));
        assert_eq!(s.light_bar, Some([0, 0, 0xff]));
        apply(&mut s, 1, &fields(&[4, 0, 0, 0, 0, 0, 0, 0, 0xff, 0, 0, 0]));
        assert_eq!(s.light_bar, Some([0xff, 0, 0]));
        // A pistol's R2: weapon resistance from 2 to 6.
        apply(&mut s, 4, &fields(&[3, 0, 0, 0, 0, 0, 0, 0, 2, 6, 3]));
        assert_eq!(
            s.triggers[1],
            Some(Trigger::Weapon {
                start: 2,
                end: 6,
                strength: 3
            })
        );
        // L2 per-zone feedback.
        apply(
            &mut s,
            7,
            &fields(&[
                2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 2, 2, 0xe8, 0x0e,
            ]),
        );
        assert_eq!(
            s.triggers[0],
            Some(Trigger::MultiFeedback([0, 0, 0, 0, 0, 0, 2, 3, 2, 2]))
        );
        // R2 vibration per zone (frequency, then 10 amplitudes), as the
        // PS5 handler passes kind 9 on.
        apply(
            &mut s,
            9,
            &fields(&[3, 0, 0, 0, 0, 0, 0, 0, 30, 0, 0, 0, 0, 0, 0, 0, 4, 8, 0]),
        );
        assert_eq!(
            s.triggers[1],
            Some(Trigger::MultiVibration {
                frequency: 30,
                amplitudes: [0, 0, 0, 0, 0, 0, 0, 4, 8, 0]
            })
        );
        // Resets.
        apply(&mut s, 2, &fields(&[3]));
        apply(&mut s, 2, &fields(&[4]));
        assert_eq!(s.triggers[1], Some(Trigger::Off));
        assert_eq!(s.light_bar, Some(LIGHT_BAR_DEFAULT));
        // Rumble is the title's own.
        let before = s;
        apply(&mut s, 0, &fields(&[1, 0, 0, 0, 0x46, 2]));
        assert_eq!(s, before);
    }
}
