//! `VICTORY_HDR_CLAMP`: pixel float colour outputs stay in the console's HDR
//! range.
//!
//! The console's pixel outputs are held to `[-65024, 65024]`. A value beyond
//! the largest finite 16-bit float (`65504`) becomes `+Inf` in a 16-bit float
//! host target, which tonemapping turns into black blobs or glitter, and a
//! NaN becomes a white spike. With `VICTORY_HDR_CLAMP` set to anything but
//! `0` (unset: off) every pixel float colour output is held to that range and
//! its NaN becomes `0.0`. Off by default so translations are unchanged unless
//! asked for; the fork this comes from has it on by default.
//!
//! Ported from MiniVI's `crates/victory-shader/src/emit/hdr.rs`.

use super::*;

/// The console's largest pixel output magnitude.
const HDR_MAX: f32 = 65024.0;

/// Whether pixel float colour outputs are clamped (`VICTORY_HDR_CLAMP`; off
/// unless set to anything but `0`).
pub fn hdr_clamp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HDR_CLAMP").is_some_and(|v| v != "0"))
}

impl Lower<'_> {
    /// Holds a pixel float colour output to `[-65024, 65024]` and zeroes its
    /// NaN (`VICTORY_HDR_CLAMP`).
    pub(super) fn clamp_hdr(&mut self, f: V) -> V {
        if !hdr_clamp_on() {
            return f;
        }
        let c = self.cur;
        let zero = self.s.m.f32(0.0f32.to_bits());
        let min = self.s.m.f32((-HDR_MAX).to_bits());
        let max = self.s.m.f32(HDR_MAX.to_bits());
        let lo = self.binary(35, f, min); // FMax
        let hi = self.binary(36, lo, max); // FMin
        let nan = self.is_nan_f32(f);
        self.s.m.select(c, nan, zero, hi)
    }
}

