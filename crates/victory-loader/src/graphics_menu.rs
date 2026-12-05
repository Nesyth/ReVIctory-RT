//! Restores the title's hidden native **Graphics** and **Dev** settings tabs,
//! hidden **Mouse / First-Person / HDR** settings inside existing tabs, the
//! native Rockstar **FPS / CPU / GPU HUD counter**, **Ultimate Edition**
//! entitlement toggle, **Enable First Person** view-mode toggle (all inside the
//! Dev tab), and the Pause Menu **Exit Game** button (`VICTORY_GRAPHICS_MENU`,
//! on unless `0`).
//!
//! What the title does (`game_scarlett_master.exe` 1.0.2.1, image offsets):
//!
//! 1. **Tab registration (`+0x23a5590` → `+0x23a5790`)**: registers Controls,
//!    Controller, Gameplay, Display, UI, Camera, Audio, and Account, omitting
//!    **Graphics** (`0x7a62ca2d`) and **Dev** (`0xea7b6536` — `Sharpness`,
//!    `Autosave`, `Autosave Overwrite Warning`). We hook the Display call at
//!    `+0x23a5665` to also register **Graphics** and **Dev**.
//! 2. **Text fallback (`+0x37580d0`)**: wraps the central text-entry lookup.
//!    Native text database entries always win; only on `NULL` does it return a
//!    static `FakeTextEntry` carrying English labels/descriptions for stripped
//!    Graphics, Dev, Mouse, and First-Person hashes.
//! 3. **Widget hygiene & hidden-setting unlocks (`+0x23a36d0`)**:
//!    - Titles useful untitled Advanced Graphics BOOLs (`motionBlur`,
//!      `sharpenEnabled`, `waterReflectionSSR`, `volumetricsRaymarchResolutionUnclamped`)
//!      and hides 10 unbounded/internal Graphics fields.
//!    - Un-hides console-gated settings whose `DAT_1498cbba0` (`+0x98cbba0`)
//!      visibility condition is hardcoded off in `FUN_142243190`:
//!      - `vis_cond == 5 && vis_exp == 1`: 4 **Mouse Sensitivity** sliders
//!        (keeping Controller `vis_exp == 0` items visible as well).
//!      - `vis_cond == 29 && vis_exp == 1`: 21 **First-Person / Secondary
//!        Controls** settings.
//!      - `vis_cond == 19 && vis_exp == 1`: in-game **HDR** On/Off toggle.
//! 4. **Dev tab custom toggles (`+0x239d631` inside `FUN_14239d470`)**:
//!    when building the **Dev** (`0xea7b6536`) tab, adds a `"Developer Tools"`
//!    section containing three native On/Off toggle widgets:
//!    - **FPS / CPU / GPU Counter** — live-toggles the native Rockstar
//!      `persistent_assets/fps_counter` HUD overlay.
//!    - **Ultimate Edition** — live-toggles Ultimate Edition entitlement checks.
//!    - **Enable First Person** — unlocks First-Person camera mode (`mode = 2`,
//!      `camFirstPersonCamera` `0xa2e92989` / metadata `0xe7f48565`) in the
//!      Camera / View button cycle.
//! 5. **Native FPS / CPU / GPU counter (`+0xcac030` & `+0xcabe40`)**:
//!    `SYS_UpdateCoreManagers` calls `FUN_140cabe40` every frame; we gate it on
//!    `FPS_COUNTER_ENABLED` and cleanly attach (`+0x5a355b0`) / detach
//!    (`+0x2a81960`) the `UIMovieView` on the main thread when toggled.
//! 6. **Ultimate Edition entitlements (`+0x22d1520` `FUN_1422d1520`)**:
//!    returns `1` for DLC/edition entitlements (excluding the hardcoded-false
//!    `0x0b119f6d` and special `0x96f02ee6` checks) when
//!    `ULTIMATE_EDITION_ENABLED` is on.
//! 7. **Pause Menu Exit Game (`+0x2356cc5` inside `FUN_142356b70`)**:
//!    forces `ExitGameVisible = 1` when calling `FUN_1423ad380` (`+0x0c`) so
//!    `Game -> Exit Game` is available in Story Mode Pause Menu.
//! 8. **First-Person camera mode (`+0x42242de`, `+0x42243d9`, `+0x4224467`,
//!    `+0x510c6b0`, `+0x427e590`)**:
//!    in 1.0.2.1 the View/Camera button (`0xbd4a4d8d` / `0xb36375c2`) only
//!    cycles Third-Person distances (`0` Close → `1` Medium → `2` Far → vehicle
//!    Hood `d9 = 1`) via `FUN_1442245c0`, while First Person (`*(mgr + 0x98) = 2`,
//!    `camFirstPersonCamera` `0xa2e92989` / `0xe7f48565`) is gated behind an
//!    unbound input (`0x5596a781`) and a metadata disable flag at
//!    `**(byte**)(mgr + 0x38)`. When `FIRST_PERSON_ENABLED` is on (default ON),
//!    our hooks add normal First Person cleanly to the View button cycle
//!    (Close → Medium → Far → First Person → Close), suppress the global
//!    metadata disable flag while preserving temporary cutscene/ragdoll/cover
//!    safety, suppress `IsHoodCam` (`FUN_14510c6b0`) while in First Person so
//!    `0x6ab000` Hood rules do not override interior cockpit rules, and redirect
//!    vehicle seat/hood attach positions (`mode == 1 | 2 | 3`) in `FUN_14427e590`
//!    to `case 0` (`FUN_14427e850`, driver ped head bone transformed into
//!    vehicle-local space) so interior First Person always sits at eye level
//!    instead of the uncalibrated `seat_dside_f` pelvis cushion.
//!
//! All site bytes are compared before anything is written; another build of
//! the title is left alone and logged.

use std::ffi::c_char;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

pub use crate::title_quality::Patched;

/// Native category / section / layout hashes (`game_scarlett_master.exe` 1.0.2.1).
pub const CAT_GRAPHICS: u32 = 0x7a62_ca2d;
pub const NAME_GRAPHICS: u32 = 0xbc09_8ed9; // joaat_lo("graphics")
pub const TITLE_GRAPHICS: u32 = 0x9a46_cdb1; // "Graphics"
pub const CAT_DEV: u32 = 0xea7b_6536; // joaat_lit("Dev")
pub const NAME_DEV: u32 = 0xa159_0312; // joaat_lo("dev")
pub const LAYOUT_DEFAULT: u32 = 0xe4df_46d5; // DEFAULT list layout

/// `boolDefault` value-conversion hash used by native On/Off toggle widgets.
const VCR_BOOL_DEFAULT: u32 = 0x471b_54f1;
/// `joaat_lit("Toggle")` — UI control template hash for `settings_list_item_toggle`.
const TYPE_TOGGLE: u32 = 0x21fd_55a2;

/// Synthetic label hashes assigned to untitled Advanced Graphics BOOLs and the
/// custom Dev tab / Developer Tools toggles.
const SYNTH_TITLE_MOTION_BLUR: u32 = 0x7100_0001;
const SYNTH_DESC_MOTION_BLUR: u32 = 0x7100_0002;
const SYNTH_TITLE_SHARPEN_ENABLED: u32 = 0x7100_0003;
const SYNTH_DESC_SHARPEN_ENABLED: u32 = 0x7100_0004;
const SYNTH_TITLE_WATER_SSR: u32 = 0x7100_0005;
const SYNTH_DESC_WATER_SSR: u32 = 0x7100_0006;
const SYNTH_TITLE_VOL_UNCLAMPED: u32 = 0x7100_0007;
const SYNTH_DESC_VOL_UNCLAMPED: u32 = 0x7100_0008;

pub const SYNTH_TITLE_DEV: u32 = 0x7100_0010;
const SYNTH_SEC_DEV_TOOLS: u32 = 0x7100_0011;
const SYNTH_TITLE_FPS_COUNTER: u32 = 0x7100_0012;
const SYNTH_DESC_FPS_COUNTER: u32 = 0x7100_0013;
const SYNTH_TITLE_ULTIMATE_EDITION: u32 = 0x7100_0014;
const SYNTH_DESC_ULTIMATE_EDITION: u32 = 0x7100_0015;
const SYNTH_TITLE_FIRST_PERSON: u32 = 0x7100_0016;
const SYNTH_DESC_FIRST_PERSON: u32 = 0x7100_0017;

/// Input action hashes read by `FUN_1442240e0` (`camViewModeManager::Update`).
const ACTION_VIEW_CYCLE_NEXT: u32 = 0xbd4a_4d8d;
const ACTION_VIEW_CYCLE_ALT: u32 = 0xb363_75c2;

/// Runtime toggle state for the native Rockstar FPS / CPU / GPU HUD counter.
static FPS_COUNTER_ENABLED: AtomicBool = AtomicBool::new(false);
/// Tracks whether the loaded `persistent_assets/fps_counter` movie view is
/// currently attached to the UI manager draw layer (main thread only).
static FPS_COUNTER_ATTACHED: AtomicBool = AtomicBool::new(false);
/// Previous `QueryPerformanceCounter` timestamp and 8-frame moving-average ring
/// used to feed live `FPS:` and `CPU:` tick deltas into `DAT_1475280b0` / `DAT_1475280e0`.
static FPS_LAST_QPC: AtomicU64 = AtomicU64::new(0);
static FPS_RING_IDX: AtomicUsize = AtomicUsize::new(0);
static FPS_RING_DT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Runtime toggle state for Ultimate Edition entitlement overrides (default ON).
static ULTIMATE_EDITION_ENABLED: AtomicBool = AtomicBool::new(true);
/// Runtime toggle state for enabling First-Person camera mode in View cycling (default ON).
static FIRST_PERSON_ENABLED: AtomicBool = AtomicBool::new(true);
/// Enabled by [`apply_asked`] in live runs so Dev toggle changes persist to
/// `%LOCALAPPDATA%\revictory\dev_settings.ini` without unit tests touching disk.
static PERSIST_DEV_SETTINGS: AtomicBool = AtomicBool::new(false);
/// Last observed `camViewModeManager` singleton (`0x2b95ea5e`), updated every frame.
static LAST_VIEW_MODE_MGR: AtomicUsize = AtomicUsize::new(0);
/// Set on the exact frame a View-button press exits First Person so the
/// subsequent `CycleViewMode` call lands cleanly on Third-Person Close (`0`).
static FP_JUST_EXITED: AtomicBool = AtomicBool::new(false);
/// Tracks whether First Person (`mode == 2`) was active on the previous frame
/// so state transitions are logged once.
static FP_WAS_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Packed diagnostic snapshot `(now_fp, in_veh, cam_dir_bec, cam_hash)` so
/// vehicle / camera-class transitions while First Person is active log once.
static FP_LAST_DIAG: AtomicU64 = AtomicU64::new(0);
/// Bitmask of `FUN_14427e590` attach modes already logged (prevents 2x/frame
/// log spam when `mode=0` and `mode=2` both evaluate every frame in vehicles).
static FP_LOGGED_MODES: AtomicU32 = AtomicU32::new(0);
/// Cached immutable metadata pointer from `mode == 0` (`FUN_14427e850`), carrying
/// the native ped head/eye bone tag at `+0x20` and head-to-eye offset at `+0x40`.
static FP_HEAD_META_PTR: AtomicUsize = AtomicUsize::new(0);

/// 16-byte-aligned fallback metadata (`0x44c410da`) used only if a vehicle
/// attach frame runs before `mode == 0` has been observed once. Sets bone tag
/// `+0x20 = 0x796e` (`SKEL_Head`) and `+0xb9 = 0` (`blend = 1.0`).
#[repr(C, align(16))]
struct FallbackHeadMeta([u8; 0xc0]);

const fn make_fallback_head_meta() -> FallbackHeadMeta {
    let mut buf = [0u8; 0xc0];
    let bone = 0x796eu32.to_le_bytes(); // RAGE SKEL_Head
    buf[0x20] = bone[0];
    buf[0x21] = bone[1];
    buf[0x22] = bone[2];
    buf[0x23] = bone[3];
    FallbackHeadMeta(buf)
}

static FALLBACK_HEAD_META: FallbackHeadMeta = make_fallback_head_meta();

/// Base address of the patched title image (used by runtime callbacks).
static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
/// Runtime addresses populated during [`apply`] (supports synthetic unit tests).
static ADDR_COND_ATTR_ID: AtomicUsize = AtomicUsize::new(0);
static ADDR_FPS_LOADED_FLAG: AtomicUsize = AtomicUsize::new(0);
static ADDR_FPS_LAYER_ID: AtomicUsize = AtomicUsize::new(0);
static ADDR_FPS_FRAME_TICKS: AtomicUsize = AtomicUsize::new(0);
static ADDR_FPS_WAIT_TICKS: AtomicUsize = AtomicUsize::new(0);
static ADDR_FPS_WAIT_START: AtomicUsize = AtomicUsize::new(0);
static ADDR_FPS_WAIT_END: AtomicUsize = AtomicUsize::new(0);
static ADDR_GET_UI_MGR: AtomicUsize = AtomicUsize::new(0);
static ADDR_GET_MOVIE_VIEW: AtomicUsize = AtomicUsize::new(0);
static ADDR_ATTACH_MOVIE_VIEW: AtomicUsize = AtomicUsize::new(0);
static ADDR_DETACH_MOVIE_VIEW: AtomicUsize = AtomicUsize::new(0);
static ADDR_COUNT_SECTIONS: AtomicUsize = AtomicUsize::new(0);
static ADDR_GET_SECTION: AtomicUsize = AtomicUsize::new(0);
static ADDR_GROW_VEC: AtomicUsize = AtomicUsize::new(0);
static ADDR_TOGGLE_BASE_CTOR: AtomicUsize = AtomicUsize::new(0);
static ADDR_TOGGLE_VT1: AtomicUsize = AtomicUsize::new(0);
static ADDR_TOGGLE_VT2: AtomicUsize = AtomicUsize::new(0);
static ADDR_HAS_INPUT_ACTION: AtomicUsize = AtomicUsize::new(0);
static ADDR_CYCLE_VIEW_MODE: AtomicUsize = AtomicUsize::new(0);
static ADDR_ENFORCE_FP: AtomicUsize = AtomicUsize::new(0);
static ADDR_SET_VIEW_MODE: AtomicUsize = AtomicUsize::new(0);
static ADDR_GAMEPLAY_DIRECTOR_PTR: AtomicUsize = AtomicUsize::new(0);
static ADDR_FOLLOW_VEHICLE_PTR: AtomicUsize = AtomicUsize::new(0);
static ADDR_FP_ATTACH_ORIG: AtomicUsize = AtomicUsize::new(0);
static ADDR_FP_HEAD_POS: AtomicUsize = AtomicUsize::new(0);
static ADDR_FP_PITCH_OFFSET: AtomicUsize = AtomicUsize::new(0);

/// Cloned vtables for our custom native On/Off toggle widgets (populated in
/// [`apply`] from `PTR_FUN_1461c5f50` (10 slots) and `PTR_FUN_1461c5fa0` (14 slots)).
const VT0_SLOTS: usize = 10;
const VT9_SLOTS: usize = 14;
static CUSTOM_VT0: [AtomicUsize; VT0_SLOTS] = [const { AtomicUsize::new(0) }; VT0_SLOTS];
static CUSTOM_VT9: [AtomicUsize; VT9_SLOTS] = [const { AtomicUsize::new(0) }; VT9_SLOTS];

/// Case-sensitive JOAAT (`parMemberData.m_hash`) values of internal/PC-only
/// fields that have no title or unbounded ranges and should be hidden in the
/// native Graphics tab.
const HIDDEN_MEMBER_HASHES: &[u32] = &[
    0x091f_9f90, // video.uiOverlay (no Title)
    0x7c9e_4cac, // video.adapterIndex (unbounded UINT 0..u32::MAX)
    0xe666_7002, // video.outputIndex (unbounded UINT 0..u32::MAX)
    0xf4e9_3d4c, // advancedGraphics.textureStreamingQuality (no Title, 0..0 enum)
    0x0af3_377d, // advancedGraphics.lensFlaresScreenResDivExponent (no Title, unbounded INT)
    0xa8d2_e681, // advancedGraphics.pedMaxTextureQuality (no Title, 0..0 enum)
    0xb449_51e0, // advancedGraphics.pedPropMaxTextureQuality (no Title, 0..0 enum)
    0x6cba_1e7f, // advancedGraphics.imposterQuality (no Title, 0..0 enum)
    0xe63a_6729, // advancedGraphics.waterReflectionResX (no Title, unbounded INT)
    0xe071_5b97, // advancedGraphics.waterReflectionResY (no Title, unbounded INT)
];

/// Case-sensitive JOAAT (`parMemberData.m_hash`) values of useful untitled
/// `BOOL` fields in `advancedGraphics` that receive synthetic titles.
const SYNTH_TITLED_MEMBERS: &[(u32, u32, u32)] = &[
    (0x7d93_2e4b, SYNTH_TITLE_MOTION_BLUR, SYNTH_DESC_MOTION_BLUR), // motionBlur
    (0x9f90_65ee, SYNTH_TITLE_SHARPEN_ENABLED, SYNTH_DESC_SHARPEN_ENABLED), // sharpenEnabled
    (0x3140_9a4f, SYNTH_TITLE_WATER_SSR, SYNTH_DESC_WATER_SSR), // waterReflectionSSR
    (0x8ac8_9895, SYNTH_TITLE_VOL_UNCLAMPED, SYNTH_DESC_VOL_UNCLAMPED), // volumetricsRaymarchResolutionUnclamped
];

/// Minimal `CTextEntry` vtable matching all five virtual slots called by
/// `FUN_14375d280` (`CText::TryGet`), `FUN_140c3f3e0` (`fwui` localized text),
/// and `FUN_140c3f6b0` (grammatical variant lookup).
#[repr(C)]
struct FakeTextEntryVtable {
    dtor: extern "system" fn(*const FakeTextEntry),
    get_text: extern "system" fn(*const FakeTextEntry, u8, *mut u8) -> u8,
    get_flag_10: extern "system" fn(*const FakeTextEntry) -> u8,
    get_flag_18: extern "system" fn(*const FakeTextEntry) -> u8,
    get_flag_20: extern "system" fn(*const FakeTextEntry) -> u8,
    get_flag_28: extern "system" fn(*const FakeTextEntry) -> u8,
}

#[repr(C)]
struct FakeTextEntry {
    vtable: &'static FakeTextEntryVtable,
    text: *const c_char,
}

// SAFETY: `FakeTextEntry` is immutable after construction and only points to
// `'static` NUL-terminated ASCII string literals and a `'static` vtable.
unsafe impl Sync for FakeTextEntry {}

extern "system" fn fake_dtor(_this: *const FakeTextEntry) {}

extern "system" fn fake_get_text(this: *const FakeTextEntry, _variant: u8, out_buf: *mut u8) -> u8 {
    if this.is_null() || out_buf.is_null() {
        return 0;
    }
    // SAFETY: Both `FUN_14375d280` and `FUN_140c3f3e0` pass a 32-byte
    // zero-initialized result buffer whose `const char*` text slot is at +0x18.
    unsafe {
        out_buf.add(0x18).cast::<*const c_char>().write((*this).text);
    }
    1
}

extern "system" fn fake_flag_zero(_this: *const FakeTextEntry) -> u8 {
    0
}

static FAKE_VTABLE: FakeTextEntryVtable = FakeTextEntryVtable {
    dtor: fake_dtor,
    get_text: fake_get_text,
    get_flag_10: fake_flag_zero,
    get_flag_18: fake_flag_zero,
    get_flag_20: fake_flag_zero,
    get_flag_28: fake_flag_zero,
};

struct TextItem {
    hash: u32,
    entry: FakeTextEntry,
}

const fn item(hash: u32, text: &'static [u8]) -> TextItem {
    assert!(!text.is_empty() && text[text.len() - 1] == 0, "text must be NUL-terminated");
    TextItem {
        hash,
        entry: FakeTextEntry { vtable: &FAKE_VTABLE, text: text.as_ptr().cast() },
    }
}

/// Complete English fallback text table for the Graphics, Dev, Mouse, and
/// First-Person settings entries, **sorted strictly ascending by `hash`** for
/// `O(log n)` binary search.
static TEXT_TABLE: &[TextItem] = &[
    // 0x00..0x0f
    item(0x0026_e7f8, b"Adjusts overall water rendering quality.\0"), // waterQuality desc
    item(0x01f0_6877, b"First Person Vehicle Field of View\0"), // cond 29 FP vehicle FOV
    item(0x0406_ae28, b"Adjusts deep-surface material detail and blending quality.\0"), // deepsurfaceQuality desc
    item(0x053f_8e3b, b"Directional Screen Space Shadows\0"), // directionalScreenSpaceShadowQuality
    item(0x0612_7053, b"Adjusts volumetric lighting quality for fog and clouds.\0"), // volumetricsLightingQuality desc
    item(0x0651_dd7e, b"Adjusts ambient lighting quality and indirect shading detail.\0"), // ambientLightingQuality desc
    item(0x07ba_ef5d, b"Scales overall graphics quality between Performance and Quality.\0"), // graphicsQualityPreset desc
    item(0x0a00_2f12, b"Terrain Shadow Quality\0"), // terrainShadowQuality
    item(0x0a18_1927, b"Adjusts vertical camera look sensitivity when using a mouse.\0"), // cond 5 mouse look V desc
    item(0x0b25_dfcf, b"FSR Quality\0"), // fsrQuality
    item(0x0bd3_a384, b"Water Lighting Quality\0"), // waterLightingQuality
    item(0x0bf6_1c5c, b"Resolution Scaling Mode\0"), // scalingMode
    item(0x0e57_fd01, b"Adjusts water surface wave simulation detail.\0"), // waterSurfaceWaveSimQuality desc
    item(0x0f98_6bb4, b"Tessellation\0"), // tessellation
    // 0x10..0x1f
    item(0x104a_c344, b"Adjusts resolution and detail of mirror reflections.\0"), // mirrorQuality desc
    item(0x133d_df31, b"Enables asynchronous compute queues on the GPU.\0"), // asyncComputeEnabled desc
    item(0x1501_c237, b"Ray-Traced Directional Shadows\0"), // rtDirectionalShadows
    item(0x1551_c556, b"Enables first-person camera movement during combat rolls.\0"), // cond 29 combat roll desc
    item(0x156c_b7a1, b"Adjusts vertical aiming sensitivity when using a mouse.\0"), // cond 5 mouse aim V desc
    item(0x17ff_61df, b"Adjusts lighting accuracy on particle effects.\0"), // particleLightingQuality desc
    item(0x1861_e5a6, b"Target Frame Rate\0"), // desiredFPS
    item(0x18ec_72d6, b"Selects the display output.\0"), // outputIndex desc
    item(0x1968_611c, b"First Person Control Scheme\0"), // cond 29 FP control scheme
    item(0x19c1_ad65, b"Anisotropic Filtering\0"), // anisotropicFiltering
    item(0x1a2c_3409, b"Special\0"), // QualityEnum[5]
    item(0x1c34_418e, b"Adjusts real-time global illumination quality.\0"), // globalIlluminationQuality desc
    item(0x1e97_cf85, b"FSR Sharpening\0"), // fsrSharpen
    // 0x20..0x2f
    item(0x207c_42a3, b"Automatically levels the first-person camera while moving.\0"), // cond 29 auto-level desc
    item(0x21ea_1218, b"Alpha Transmission\0"), // alphaTransmission
    item(0x2282_abf1, b"Grass Shadows\0"), // shadowGrassShadows
    item(0x2468_2e0b, b"Enables geometric tessellation on trees.\0"), // treeTessellationEnabled desc
    item(0x24cb_1f6c, b"Water Reflection Quality\0"), // waterReflectionQuality
    item(0x24e6_fd43, b"Ray-Traced Local Shadows\0"), // rtLocalShadows
    item(0x28a4_3c76, b"Video\0"), // Section: Video
    item(0x29c3_9892, b"Enables extended long shadows during sunrise and sunset.\0"), // shadowLongShadows desc
    item(0x29cb_2e71, b"Damage Models\0"), // damageModelsEnabled
    item(0x2aa5_adda, b"Grass LOD Scale\0"), // grassLod
    item(0x2e08_b6ee, b"Selects fullscreen display resolution.\0"), // resolutionFullscreen desc
    item(0x2fe9_195e, b"Adjusts local light shadow map resolution and quality.\0"), // localShadowQuality desc
    // 0x30..0x3f
    item(0x328d_c9f4, b"BVH Quality\0"), // bvhQuality
    item(0x32ac_bb73, b"Deep Surface Quality\0"), // deepsurfaceQuality
    item(0x33b7_0478, b"Enables head bobbing motion while moving in first person.\0"), // cond 29 head bob desc
    item(0x3591_e44e, b"Adjusts volumetric fog, clouds, and atmosphere quality.\0"), // volumetricsQuality desc
    item(0x3a79_f82a, b"Scales geometry level-of-detail distance across the world.\0"), // lodScale desc
    item(0x3df5_6743, b"Water Refraction Quality\0"), // waterRefractionQuality
    item(0x3e8c_994e, b"Hair Quality\0"), // hairQuality
    item(0x3f5a_ef60, b"First Person Head Bobbing\0"), // cond 29 FP head bob
    item(0x3fd4_5547, b"Lighting Quality\0"), // lightingQuality
    // 0x40..0x4f
    item(0x4075_6049, b"Adjusts horizontal camera look sensitivity when using a mouse.\0"), // cond 5 mouse look H desc
    item(0x41f7_2f8c, b"Enables shadows cast onto and by particle effects.\0"), // shadowParticleShadows desc
    item(0x4228_4d54, b"Keeps the camera in first person while ragdolling.\0"), // cond 29 ragdoll desc
    item(0x4399_8925, b"Triple Buffering\0"), // tripleBuffered
    item(0x479c_9364, b"Vehicle LOD Bias\0"), // vehicleLodBias
    item(0x4823_f6ea, b"Adjusts the on-foot field of view in first person.\0"), // cond 29 FP on-foot FOV desc
    item(0x4b91_c0f1, b"Water Wave Simulation\0"), // waterSurfaceWaveSimQuality
    item(0x4c71_6b1d, b"Adjusts overall direct and dynamic lighting quality.\0"), // lightingQuality desc
    item(0x4cad_0abe, b"Adjusts physics simulation accuracy for strand hair.\0"), // hairSimulationQuality desc
    item(0x4cc0_bc67, b"Adjusts vehicle level-of-detail switching distance.\0"), // vehicleLodBias desc
    item(0x4d02_1b51, b"Particle Lighting Quality\0"), // particleLightingQuality
    item(0x4d14_a412, b"Adjusts planar and screen-space water reflection quality.\0"), // waterReflectionQuality desc
    item(0x4e4c_6a04, b"Adjusts skin and translucent material subsurface scattering quality.\0"), // subsurfaceScatterQuality desc
    // 0x50..0x5f
    item(0x50a5_e9c8, b"Ultra\0"), // QualityEnum[3]
    item(0x51b0_58b3, b"Output Monitor\0"), // outputIndex
    item(0x544b_440f, b"Particle Quality\0"), // particleQuality
    item(0x56b9_4203, b"First Person Auto-Center Delay\0"), // cond 29 FP auto-center
    item(0x588b_587f, b"Global Illumination Quality\0"), // globalIlluminationQuality
    item(0x58c6_a7b7, b"Adjusts parallax occlusion mapping detail on surfaces.\0"), // POMQuality desc
    item(0x5c7b_b3e9, b"Adjusts character strand hair rendering quality.\0"), // hairQuality desc
    item(0x5c98_9df7, b"Medium\0"), // QualityEnum[1]
    // 0x60..0x6f
    item(0x601b_87d8, b"Parallax Occlusion Mapping\0"), // POMQuality
    item(0x64b6_7320, b"Adjusts screen-space directional contact shadow detail.\0"), // directionalScreenSpaceShadowQuality desc
    item(0x6834_d987, b"Particle Shadows\0"), // shadowParticleShadows
    item(0x6896_de76, b"Ambient Lighting Quality\0"), // ambientLightingQuality
    item(0x690e_11f7, b"Synchronizes frame presentation with display refresh.\0"), // vSync desc
    item(0x6aba_c474, b"Adjusts terrain geometry and surface shading detail.\0"), // terrainQuality desc
    item(0x6bf1_43e4, b"Refresh Rate\0"), // refreshRate
    // 0x70..0x7f
    item(0x70a9_f115, b"Adjusts water lighting and scattering detail.\0"), // waterLightingQuality desc
    SYNTH_ITEM_71000001,
    SYNTH_ITEM_71000002,
    SYNTH_ITEM_71000003,
    SYNTH_ITEM_71000004,
    SYNTH_ITEM_71000005,
    SYNTH_ITEM_71000006,
    SYNTH_ITEM_71000007,
    SYNTH_ITEM_71000008,
    SYNTH_ITEM_71000010,
    SYNTH_ITEM_71000011,
    SYNTH_ITEM_71000012,
    SYNTH_ITEM_71000013,
    SYNTH_ITEM_71000014,
    SYNTH_ITEM_71000015,
    SYNTH_ITEM_71000016,
    SYNTH_ITEM_71000017,
    item(0x713d_c7eb, b"Adjusts sun and moon directional shadow cascade resolution.\0"), // directionalShadowQuality desc
    item(0x727f_c65c, b"Graphics Quality Preset\0"), // graphicsQualityPreset
    item(0x73c2_58a0, b"Soft Shadows\0"), // shadowSoftShadows
    item(0x7444_526c, b"Adjusts distant world heightfield shadow quality.\0"), // worldHeightShadowQuality desc
    item(0x75c7_0485, b"Scattering Volume Quality\0"), // scatteringVolumeQuality
    item(0x75f8_0ed6, b"Adjusts GPU memory budget allocated to strand hair.\0"), // hairGpuMemoryBudget desc
    item(0x78f7_6acc, b"Texture Quality\0"), // textureQuality
    item(0x7913_3599, b"First Person Ragdoll\0"), // cond 29 FP ragdoll
    item(0x79fb_2767, b"Fur Quality\0"), // furDisplayQuality
    item(0x7cc2_c84b, b"Controls first-person camera behavior while swimming underwater.\0"), // cond 29 underwater desc
    item(0x7eb7_28dd, b"Ray-Traced LOD Light Shadows\0"), // rtLODLightShadows
    // 0x80..0x8f
    item(0x82cb_a269, b"Local Shadow Quality\0"), // localShadowQuality
    item(0x8916_3eb1, b"Directional Shadow Quality\0"), // directionalShadowQuality
    item(0x893e_9ed3, b"Volumetrics Quality\0"), // volumetricsQuality
    item(0x8956_da84, b"Adjusts geometric tessellation detail on water surfaces.\0"), // waterTessellationQuality desc
    item(0x8a44_6cc3, b"Volumetrics Raymarch Quality\0"), // volumetricsRaymarchQuality
    item(0x8d01_bf56, b"Enables MSAA smoothing on the in-game map.\0"), // mapMSAA desc
    item(0x8df8_8222, b"Hair Simulation Quality\0"), // hairSimulationQuality
    item(0x8ef0_e277, b"Ray-Traced Dynamic Shadows\0"), // rtDynamicShadows
    // 0x90..0x9f
    item(0x9016_bdb5, b"Adjusts temporal anti-aliasing quality.\0"), // taa desc
    item(0x949a_6d1e, b"Temporal Anti-Aliasing (TAA)\0"), // taa
    item(0x965f_44b5, b"Adjusts particle density and rendering quality.\0"), // particleQuality desc
    item(0x975c_4ddd, b"Selects fullscreen display refresh rate.\0"), // refreshRate desc
    item(0x9781_55a1, b"Map MSAA\0"), // mapMSAA
    item(0x9a2d_44bb, b"First Person Auto-Level Camera\0"), // cond 29 FP auto-level
    item(0x9a46_cdb1, b"Graphics\0"), // Tab & Section: Graphics
    item(0x9c1c_c48d, b"High\0"), // QualityEnum[2]
    item(0x9c47_ea42, b"Terrain Quality\0"), // terrainQuality
    item(0x9d5c_3548, b"Enables colored shadow tinting through semi-transparent surfaces.\0"), // shadowAlphaTintedShadows desc
    item(0x9e79_b35c, b"Adjusts surface geometric tessellation detail.\0"), // tessellation desc
    item(0x9fc8_6f40, b"Sharpen Intensity\0"), // sharpenIntensity
    // 0xa0..0xaf
    item(0xa0c6_63f9, b"Adjusts the aiming response curve for camera input.\0"), // cond 29 aim response curve desc
    item(0xa16c_8c72, b"Enables detailed mesh deformation and damage models.\0"), // damageModelsEnabled desc
    item(0xa178_3cb0, b"Tree Tessellation\0"), // treeTessellationEnabled
    item(0xa7f0_9a54, b"Adjusts water physics simulation complexity.\0"), // waterSimulationQuality desc
    item(0xaa79_3d00, b"Adjusts shadow quality for alpha-tested foliage and decals.\0"), // shadowAlphaShadowQuality desc
    item(0xaadb_87cf, b"Volumetrics Lighting Quality\0"), // volumetricsLightingQuality
    item(0xac7d_ca88, b"World Height Shadow Quality\0"), // worldHeightShadowQuality
    item(0xaf06_fc15, b"Adjusts shadow casting quality for grass and ground foliage.\0"), // shadowGrassShadows desc
    // 0xb0..0xbf
    item(0xb287_b54a, b"Fullscreen Resolution\0"), // resolutionFullscreen
    item(0xb520_3db4, b"Adjusts shadow edge softening and penumbra quality.\0"), // shadowSoftShadows desc
    item(0xb95f_c799, b"LOD Scale\0"), // lodScale
    item(0xb96b_da6d, b"Mirror Quality\0"), // mirrorQuality
    item(0xba2b_2657, b"Tree Quality\0"), // treeQuality
    item(0xbc82_3ad0, b"Adjusts anisotropic texture filtering level.\0"), // anisotropicFiltering desc
    item(0xbed6_0833, b"Adjusts animal and clothing fur rendering detail.\0"), // furDisplayQuality desc
    // 0xc0..0xcf
    item(0xc01f_7b03, b"Adjusts the vehicle field of view in first person.\0"), // cond 29 FP vehicle FOV desc
    item(0xc43d_3b9f, b"Water Quality\0"), // waterQuality
    item(0xc463_1129, b"Selects internal render resolution scaling ratio.\0"), // scalingMode desc
    item(0xc527_c1e7, b"Decal Quality\0"), // decalQuality
    item(0xc750_6fee, b"Custom\0"), // QualityEnum[4]
    item(0xc7a6_d2dd, b"First Person Combat Roll\0"), // cond 29 FP combat roll
    item(0xca83_aa05, b"Water Tessellation Quality\0"), // waterTessellationQuality
    item(0xcb87_dff1, b"Adjusts ray-tracing BVH acceleration structure detail.\0"), // bvhQuality desc
    item(0xcd5e_3071, b"Adjusts horizontal aiming sensitivity when using a mouse.\0"), // cond 5 mouse aim H desc
    item(0xcd67_6af6, b"Reflection Quality\0"), // reflectionQuality
    item(0xcf76_9761, b"Adjusts underwater light refraction detail.\0"), // waterRefractionQuality desc
    // 0xd0..0xdf
    item(0xd06f_3e3c, b"Enables triple-buffered frame presentation.\0"), // tripleBuffered desc
    item(0xd196_8c6c, b"Adjusts atmospheric scattering volume resolution.\0"), // scatteringVolumeQuality desc
    item(0xd1cc_b6de, b"Async Compute\0"), // asyncComputeEnabled
    item(0xd4f7_38df, b"Low\0"), // QualityEnum[0]
    item(0xd562_56b3, b"Selects the graphics adapter.\0"), // adapterIndex desc
    item(0xd5c4_a187, b"Water Simulation Quality\0"), // waterSimulationQuality
    item(0xd683_24f2, b"Adjusts volumetric raymarching sample quality.\0"), // volumetricsRaymarchQuality desc
    item(0xd822_7d6b, b"Adjusts post-process image sharpening strength.\0"), // sharpenIntensity desc
    item(0xd933_1a9f, b"Sets the target frame rate for dynamic resolution scaling.\0"), // desiredFPS desc
    item(0xd95a_c7f9, b"First Person On-Foot Field of View\0"), // cond 29 FP on-foot FOV
    item(0xda15_102a, b"Selects AMD FidelityFX Super Resolution quality preset.\0"), // fsrQuality desc
    item(0xdb35_8169, b"Adjusts terrain self-shadowing quality.\0"), // terrainShadowQuality desc
    item(0xdbb5_0da8, b"Adjusts world decal density and fade distance.\0"), // decalQuality desc
    // 0xe0..0xef
    item(0xe017_741f, b"Switches to third-person view while taking cover in first person.\0"), // cond 29 FP cover desc
    item(0xe0b5_f504, b"Alpha Shadow Quality\0"), // shadowAlphaShadowQuality
    item(0xe0fd_16f8, b"Long Shadows\0"), // shadowLongShadows
    item(0xe195_934b, b"Advanced Graphics\0"), // Section: Advanced Graphics
    item(0xe2fa_d124, b"Adjusts how quickly the first-person camera auto-centers.\0"), // cond 29 auto-center desc
    item(0xe79c_3f8f, b"Alpha-Tinted Shadows\0"), // shadowAlphaTintedShadows
    item(0xe8f5_471e, b"Adjusts environment and ray-traced reflection quality.\0"), // reflectionQuality desc
    item(0xee79_4b6c, b"Scales grass drawing distance and density.\0"), // grassLod desc
    item(0xefd8_009a, b"First Person Third-Person Cover\0"), // cond 29 FP third-person cover
    // 0xf0..0xff
    item(0xf3ad_0f6f, b"Adjusts texture resolution and streaming detail.\0"), // textureQuality desc
    item(0xf45e_fb84, b"Adjusts FSR contrast-adaptive sharpening strength.\0"), // fsrSharpen desc
    item(0xf77d_32f9, b"Hair GPU Memory Budget\0"), // hairGpuMemoryBudget
    item(0xfa0f_3db5, b"Subsurface Scattering\0"), // subsurfaceScatterQuality
    item(0xfb0e_70c2, b"VSync\0"), // vSync
    item(0xff7f_05de, b"Graphics Adapter\0"), // adapterIndex
    item(0xffeb_863e, b"Adjusts tree foliage density and rendering quality.\0"), // treeQuality desc
];

const SYNTH_ITEM_71000001: TextItem = item(SYNTH_TITLE_MOTION_BLUR, b"Motion Blur\0");
const SYNTH_ITEM_71000002: TextItem = item(SYNTH_DESC_MOTION_BLUR, b"Enables camera and object motion blur.\0");
const SYNTH_ITEM_71000003: TextItem = item(SYNTH_TITLE_SHARPEN_ENABLED, b"Image Sharpening\0");
const SYNTH_ITEM_71000004: TextItem = item(SYNTH_DESC_SHARPEN_ENABLED, b"Enables post-process image sharpening.\0");
const SYNTH_ITEM_71000005: TextItem = item(SYNTH_TITLE_WATER_SSR, b"Water Screen-Space Reflections\0");
const SYNTH_ITEM_71000006: TextItem = item(SYNTH_DESC_WATER_SSR, b"Enables screen-space reflections on water surfaces.\0");
const SYNTH_ITEM_71000007: TextItem = item(SYNTH_TITLE_VOL_UNCLAMPED, b"Unclamped Volumetrics Resolution\0");
const SYNTH_ITEM_71000008: TextItem = item(SYNTH_DESC_VOL_UNCLAMPED, b"Allows volumetric raymarching resolution to scale unclamped.\0");
const SYNTH_ITEM_71000010: TextItem = item(SYNTH_TITLE_DEV, b"Dev\0");
const SYNTH_ITEM_71000011: TextItem = item(SYNTH_SEC_DEV_TOOLS, b"Developer Tools\0");
const SYNTH_ITEM_71000012: TextItem = item(SYNTH_TITLE_FPS_COUNTER, b"FPS / CPU / GPU Counter\0");
const SYNTH_ITEM_71000013: TextItem =
    item(SYNTH_DESC_FPS_COUNTER, b"Displays the native Rockstar FPS, CPU, and GPU performance counter HUD overlay.\0");
const SYNTH_ITEM_71000014: TextItem = item(SYNTH_TITLE_ULTIMATE_EDITION, b"Ultimate Edition\0");
const SYNTH_ITEM_71000015: TextItem =
    item(SYNTH_DESC_ULTIMATE_EDITION, b"Unlocks Ultimate Edition entitlements and bonus content checks.\0");
const SYNTH_ITEM_71000016: TextItem = item(SYNTH_TITLE_FIRST_PERSON, b"Enable First Person\0");
const SYNTH_ITEM_71000017: TextItem =
    item(SYNTH_DESC_FIRST_PERSON, b"Adds First Person camera mode to the Camera / View button cycle.\0");

/// Looks up a fallback English text entry by label hash, returning `NULL` if
/// not present in [`TEXT_TABLE`].
pub extern "system" fn text_entry_fallback(hash: u32) -> *const u8 {
    match TEXT_TABLE.binary_search_by_key(&hash, |it| it.hash) {
        Ok(idx) => std::ptr::from_ref(&TEXT_TABLE[idx].entry).cast(),
        Err(_) => std::ptr::null(),
    }
}

/// Identifies which runtime toggle a [`CustomToggleWidget`] drives.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ToggleKind {
    FpsCounter = 1,
    UltimateEdition = 2,
    FirstPerson = 3,
}

/// Heap-allocated native settings On/Off toggle widget matching the layout of
/// `FUN_14239f700` (bytes `0x00..0x55`) plus our [`ToggleKind`] tag at `+0x60`.
#[repr(C, align(16))]
struct CustomToggleWidget {
    raw: [u8; 0x60],
    kind: u8,
    _pad: [u8; 15],
}

extern "system" fn custom_toggle_dtor_vt0(this: *mut u8, delete_flag: i32) -> *mut u8 {
    if !this.is_null() && delete_flag != 0 {
        // SAFETY: `this` was allocated via `Box::into_raw(Box::new(CustomToggleWidget { .. }))`.
        unsafe {
            drop(Box::from_raw(this.cast::<CustomToggleWidget>()));
        }
    }
    this
}

extern "system" fn custom_toggle_dtor_vt9(this_plus_48: *mut u8, delete_flag: i32) -> *mut u8 {
    if this_plus_48.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `vt9` lives at offset `+0x48` inside `CustomToggleWidget`.
    let base = unsafe { this_plus_48.sub(0x48) };
    custom_toggle_dtor_vt0(base, delete_flag)
}

extern "system" fn custom_toggle_is_visible(this: *mut u8) -> u32 {
    if !this.is_null() {
        // SAFETY: `+0x38` is the widget visibility state byte (`0` = visible & enabled).
        unsafe {
            this.add(0x38).write(0);
        }
    }
    1
}

extern "system" fn custom_toggle_on_changed(
    this_plus_48: *mut u8,
    _a2: usize,
    _a3: usize,
    val_ptr: *const u8,
) {
    if this_plus_48.is_null() || val_ptr.is_null() {
        return;
    }
    // SAFETY: `vt9` lives at `+0x48`, `bool` value lives at `+0x54` (`this_plus_48 + 0x0c`),
    // and our `ToggleKind` tag lives at `+0x60` (`this_plus_48 + 0x18`).
    unsafe {
        if val_ptr != this_plus_48.add(0x0c) {
            return;
        }
        let enabled = *val_ptr != 0;
        let kind = *this_plus_48.add(0x18);
        if kind == ToggleKind::FpsCounter as u8 {
            FPS_COUNTER_ENABLED.store(enabled, Ordering::Release);
            save_dev_settings_if_enabled();
            tracing::info!(enabled, "dev_menu: FPS / CPU / GPU counter toggled");
        } else if kind == ToggleKind::UltimateEdition as u8 {
            ULTIMATE_EDITION_ENABLED.store(enabled, Ordering::Release);
            save_dev_settings_if_enabled();
            tracing::info!(enabled, "dev_menu: Ultimate Edition entitlements toggled");
        } else if kind == ToggleKind::FirstPerson as u8 {
            FIRST_PERSON_ENABLED.store(enabled, Ordering::Release);
            save_dev_settings_if_enabled();
            tracing::info!(enabled, "dev_menu: Enable First Person toggled");
        }
    }
}

/// Path to the persistent Dev toggle settings file (`%LOCALAPPDATA%\revictory\dev_settings.ini`).
fn dev_settings_path() -> Option<PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA")?;
    Some(PathBuf::from(local).join("revictory").join("dev_settings.ini"))
}

fn parse_dev_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Some(true),
        "0" | "false" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn parse_dev_settings(text: &str) -> (Option<bool>, Option<bool>, Option<bool>) {
    let mut fps = None;
    let mut ult = None;
    let mut fp = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "fps_counter" => fps = parse_dev_bool(v),
                "ultimate_edition" => ult = parse_dev_bool(v),
                "first_person" => fp = parse_dev_bool(v),
                _ => {}
            }
        }
    }
    (fps, ult, fp)
}

fn format_dev_settings(fps: bool, ult: bool, fp: bool) -> String {
    format!(
        "# ReVIctory Dev tab toggle settings (saved automatically)\nfps_counter={}\nultimate_edition={}\nfirst_person={}\n",
        u8::from(fps),
        u8::from(ult),
        u8::from(fp),
    )
}

fn save_dev_settings_if_enabled() {
    if !PERSIST_DEV_SETTINGS.load(Ordering::Acquire) {
        return;
    }
    let Some(path) = dev_settings_path() else {
        return;
    };
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let body = format_dev_settings(
        FPS_COUNTER_ENABLED.load(Ordering::Acquire),
        ULTIMATE_EDITION_ENABLED.load(Ordering::Acquire),
        FIRST_PERSON_ENABLED.load(Ordering::Acquire),
    );
    if let Err(err) = std::fs::write(&path, body) {
        tracing::warn!(path = %path.display(), %err, "dev_menu: failed to save dev_settings.ini");
    } else {
        tracing::debug!(path = %path.display(), "dev_menu: saved dev_settings.ini");
    }
}

fn load_dev_settings() -> (bool, bool, bool) {
    let (mut fps, mut ult, mut fp) = (false, true, true);
    if let Some(path) = dev_settings_path()
        && let Ok(text) = std::fs::read_to_string(&path)
    {
        let (s_fps, s_ult, s_fp) = parse_dev_settings(&text);
        if let Some(v) = s_fps {
            fps = v;
        }
        if let Some(v) = s_ult {
            ult = v;
        }
        if let Some(v) = s_fp {
            fp = v;
        }
        tracing::info!(
            path = %path.display(),
            fps_counter = fps,
            ultimate_edition = ult,
            first_person = fp,
            "dev_menu: loaded saved Dev toggle settings"
        );
    }
    (fps, ult, fp)
}

/// Allocates and initializes a native On/Off toggle widget (`TYPE_TOGGLE`)
/// backed by our cloned `CUSTOM_VT0` / `CUSTOM_VT9` vtables.
///
/// # Safety
/// `ADDR_TOGGLE_BASE_CTOR`, `ADDR_TOGGLE_VT1`, `ADDR_TOGGLE_VT2`, `CUSTOM_VT0`,
/// and `CUSTOM_VT9` must have been initialized by [`apply`].
unsafe fn make_custom_toggle(
    title_hash: u32,
    desc_hash: u32,
    initial: bool,
    kind: ToggleKind,
) -> *mut u8 {
    type BaseCtor = unsafe extern "system" fn(*mut u8, *const u32, u32, u32, u32, u8, u8, u8, u8, u32);
    let base_ctor_addr = ADDR_TOGGLE_BASE_CTOR.load(Ordering::Acquire);
    let vt1 = ADDR_TOGGLE_VT1.load(Ordering::Acquire);
    let vt2 = ADDR_TOGGLE_VT2.load(Ordering::Acquire);
    if base_ctor_addr == 0 {
        return std::ptr::null_mut();
    }

    let boxed = Box::new(CustomToggleWidget { raw: [0u8; 0x60], kind: kind as u8, _pad: [0u8; 15] });
    let ptr = Box::into_raw(boxed).cast::<u8>();

    // SAFETY: `ptr` points to a fresh zeroed `CustomToggleWidget` and
    // `base_ctor_addr` is `FUN_14239ef50`. Passing `TYPE_TOGGLE` (`0x21fd55a2`)
    // selects `settings_list_item_toggle` (clean On/Off switch).
    unsafe {
        let ctor: BaseCtor = std::mem::transmute(base_ctor_addr);
        let template_id = TYPE_TOGGLE;
        ctor(ptr, &template_id, title_hash, desc_hash, 0, 0, 0, 0, 0, 0);
        ptr.cast::<usize>().write(CUSTOM_VT0.as_ptr() as usize);
        ptr.add(0x08).cast::<usize>().write(vt1);
        ptr.add(0x10).cast::<usize>().write(vt2);
        ptr.add(0x48).cast::<usize>().write(CUSTOM_VT9.as_ptr() as usize);
        ptr.add(0x50).cast::<u32>().write(VCR_BOOL_DEFAULT);
        ptr.add(0x54).write(u8::from(initial));

        // Match `FUN_14239d470` Account widget initialization: call vt0[7] (+0x38) and vt0[8] (+0x40).
        let vt0_slot7 = CUSTOM_VT0[7].load(Ordering::Acquire);
        if vt0_slot7 != 0 {
            let fn7: unsafe extern "system" fn(*mut u8) = std::mem::transmute(vt0_slot7);
            fn7(ptr);
        }
        let vt0_slot8 = CUSTOM_VT0[8].load(Ordering::Acquire);
        if vt0_slot8 != 0 {
            let fn8: unsafe extern "system" fn(*mut u8) -> u32 = std::mem::transmute(vt0_slot8);
            fn8(ptr);
        }
    }
    ptr
}

/// Appends `widget` to a settings section's `atArray<Widget*>` (`[cap, len, ptr]`),
/// growing it via `FUN_1422be480` when full.
///
/// # Safety
/// `section` must be a valid settings section returned by `FUN_14239e120`.
unsafe fn push_section_widget(section: *mut u8, widget: *mut u8) {
    type GrowVec = unsafe extern "system" fn(*mut u8, u32);
    if section.is_null() || widget.is_null() {
        return;
    }
    // SAFETY: `section` starts with `{ cap: u32, len: u32, ptr: *mut *mut u8 }`
    // matching `FUN_14239d470`.
    unsafe {
        let cap = section.cast::<u32>().read();
        let mut len = section.add(4).cast::<u32>().read();
        if len == cap {
            let grow_addr = ADDR_GROW_VEC.load(Ordering::Acquire);
            if grow_addr == 0 {
                return;
            }
            let grow: GrowVec = std::mem::transmute(grow_addr);
            let add = if len > 1 { len >> 1 } else { 1 };
            grow(section, len.saturating_add(add));
            len = section.add(4).cast::<u32>().read();
        }
        section.add(4).cast::<u32>().write(len + 1);
        let data_ptr = section.add(8).cast::<*mut *mut u8>().read();
        if !data_ptr.is_null() {
            data_ptr.add(len as usize).write(widget);
        }
    }
}

/// Hook on the `call FUN_14239e0a0(this, &item_count)` inside `FUN_14239d470`.
/// When building the **Dev** (`0xea7b6536`) tab, injects the `"Developer Tools"`
/// section with native On/Off toggles for **FPS / CPU / GPU Counter** and
/// **Ultimate Edition**, then calls `FUN_14239e0a0` to sort and count all items.
///
/// # Safety
/// `this` and `out_count` must be valid pointers passed by `FUN_14239d470`.
pub unsafe extern "system" fn dev_tab_populate_and_count(this: *mut u8, out_count: *mut i32) -> i32 {
    type CountSections = unsafe extern "system" fn(*mut u8, *mut i32) -> i32;
    type GetSection = unsafe extern "system" fn(*mut u8, *const [u32; 2]) -> *mut u8;

    let count_addr = ADDR_COUNT_SECTIONS.load(Ordering::Acquire);
    if count_addr == 0 {
        return 0;
    }
    // SAFETY: `this + 0x22c` holds the active settings category ID stored by `FUN_14239d470`.
    unsafe {
        if !this.is_null() && this.add(0x22c).cast::<u32>().read() == CAT_DEV {
            let get_sec_addr = ADDR_GET_SECTION.load(Ordering::Acquire);
            if get_sec_addr != 0 {
                let get_sec: GetSection = std::mem::transmute(get_sec_addr);
                let sec_info = [SYNTH_SEC_DEV_TOOLS, 0u32];
                let section = get_sec(this, &sec_info);
                if !section.is_null() {
                    let fps_w = make_custom_toggle(
                        SYNTH_TITLE_FPS_COUNTER,
                        SYNTH_DESC_FPS_COUNTER,
                        FPS_COUNTER_ENABLED.load(Ordering::Acquire),
                        ToggleKind::FpsCounter,
                    );
                    push_section_widget(section, fps_w);

                    let ult_w = make_custom_toggle(
                        SYNTH_TITLE_ULTIMATE_EDITION,
                        SYNTH_DESC_ULTIMATE_EDITION,
                        ULTIMATE_EDITION_ENABLED.load(Ordering::Acquire),
                        ToggleKind::UltimateEdition,
                    );
                    push_section_widget(section, ult_w);

                    let fp_w = make_custom_toggle(
                        SYNTH_TITLE_FIRST_PERSON,
                        SYNTH_DESC_FIRST_PERSON,
                        FIRST_PERSON_ENABLED.load(Ordering::Acquire),
                        ToggleKind::FirstPerson,
                    );
                    push_section_widget(section, fp_w);
                }
            }
        }
        let count_fn: CountSections = std::mem::transmute(count_addr);
        count_fn(this, out_count)
    }
}

/// Hook replacing `FUN_140cac030()` (the cloud-tunable gate for the native FPS
/// / CPU / GPU HUD counter).
pub extern "system" fn fps_counter_gate() -> u8 {
    u8::from(FPS_COUNTER_ENABLED.load(Ordering::Acquire))
}

/// Pre-update callback run at the start of `FUN_140cabe40(fps_mgr)` on the
/// main update thread. Returns `1` to run the original FPS counter update, or
/// `0` to skip it (detaching the HUD overlay cleanly if it was previously shown).
///
/// # Safety
/// `fps_mgr` must be the valid FPS counter singleton passed to `FUN_140cabe40`.
pub unsafe extern "system" fn fps_counter_pre_update(fps_mgr: *mut u8) -> u8 {
    type GetUiMgr = unsafe extern "system" fn() -> *mut u8;
    type GetMovieView = unsafe extern "system" fn(*mut u8) -> *mut u8;
    type LayerOp = unsafe extern "system" fn(*mut u8, *const u32, *mut u8);

    let enabled = FPS_COUNTER_ENABLED.load(Ordering::Acquire);
    let attached = FPS_COUNTER_ATTACHED.load(Ordering::Acquire);
    let loaded_ptr = ADDR_FPS_LOADED_FLAG.load(Ordering::Acquire) as *const u8;

    // Helper: resolve the `UIMovieView*` currently held by `fps_mgr + 8`.
    let resolve_movie_view = || -> (*mut u8, *mut u8, *const u32) {
        if fps_mgr.is_null() {
            return (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null());
        }
        let ui_mgr_addr = ADDR_GET_UI_MGR.load(Ordering::Acquire);
        let get_mv_addr = ADDR_GET_MOVIE_VIEW.load(Ordering::Acquire);
        let layer_ptr = ADDR_FPS_LAYER_ID.load(Ordering::Acquire) as *const u32;
        if ui_mgr_addr == 0 || get_mv_addr == 0 || layer_ptr.is_null() {
            return (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null());
        }
        // SAFETY: `*(fps_mgr + 8)` is the streamed `fps_counter` handle whose
        // inner movie pointer is at `+8`, matching `FUN_1423c1290`.
        unsafe {
            let handle = fps_mgr.add(8).cast::<*mut u8>().read();
            if handle.is_null() {
                return (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null());
            }
            let inner = handle.add(8).cast::<*mut u8>().read();
            if inner.is_null() {
                return (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null());
            }
            let get_ui_mgr: GetUiMgr = std::mem::transmute(ui_mgr_addr);
            let get_mv: GetMovieView = std::mem::transmute(get_mv_addr);
            let ui_mgr = get_ui_mgr();
            let mv = get_mv(inner);
            (ui_mgr, mv, layer_ptr)
        }
    };

    if enabled {
        if !attached {
            // SAFETY: `loaded_ptr` points to `DAT_1475280aa` inside the mapped title image.
            let already_loaded = !loaded_ptr.is_null() && unsafe { *loaded_ptr != 0 };
            if already_loaded {
                let attach_addr = ADDR_ATTACH_MOVIE_VIEW.load(Ordering::Acquire);
                let (ui_mgr, mv, layer_ptr) = resolve_movie_view();
                if attach_addr != 0 && !ui_mgr.is_null() && !mv.is_null() && !layer_ptr.is_null() {
                    // SAFETY: `FUN_145a355b0(ui_mgr, &layer_id, mv)` re-attaches the view.
                    unsafe {
                        let attach: LayerOp = std::mem::transmute(attach_addr);
                        attach(ui_mgr, layer_ptr, mv);
                    }
                }
            }
            // If `!already_loaded`, returning `1` lets `FUN_140cabe40` call
            // `FUN_1423c1290(fps_mgr)` which loads and attaches it immediately.
            FPS_COUNTER_ATTACHED.store(true, Ordering::Release);
        }

        // Feed live smoothed frame & CPU QPC deltas into `DAT_1475280b0[0..5]`
        // and `DAT_1475280e0[0..5]` so `FPS:` and `CPU:` display real numbers
        // alongside `GPU:` (the title's own `FUN_1423c1540`/`FUN_1423c15d0`
        // recorder leaves the read slot zero/stale on PC).
        #[cfg(windows)]
        {
            let mut now_qpc = 0i64;
            // SAFETY: `QueryPerformanceCounter` writes into `now_qpc`.
            unsafe {
                windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now_qpc);
            }
            let now = now_qpc.max(0) as u64;
            let prev = FPS_LAST_QPC.swap(now, Ordering::Relaxed);
            if prev != 0 && now > prev {
                let dt = now - prev;
                let slot = FPS_RING_IDX.fetch_add(1, Ordering::Relaxed) & 7;
                FPS_RING_DT[slot].store(dt, Ordering::Relaxed);
                let mut sum = 0u64;
                let mut count = 0u64;
                for entry in &FPS_RING_DT {
                    let v = entry.load(Ordering::Relaxed);
                    if v != 0 {
                        sum = sum.saturating_add(v);
                        count += 1;
                    }
                }
                let avg_dt = sum.checked_div(count).unwrap_or(dt);
                let wait_start_ptr = ADDR_FPS_WAIT_START.load(Ordering::Acquire) as *const u64;
                let wait_end_ptr = ADDR_FPS_WAIT_END.load(Ordering::Acquire) as *const u64;
                let wait_ticks = if !wait_start_ptr.is_null() && !wait_end_ptr.is_null() {
                    // SAFETY: both point to `DAT_14a210d98` / `DAT_14a210da0` inside the mapped image.
                    unsafe {
                        let ws = *wait_start_ptr;
                        let we = *wait_end_ptr;
                        if we >= ws {
                            let w = we - ws;
                            if w < avg_dt { w } else { 0 }
                        } else {
                            0
                        }
                    }
                } else {
                    0
                };
                let frame_arr = ADDR_FPS_FRAME_TICKS.load(Ordering::Acquire) as *mut u64;
                let wait_arr = ADDR_FPS_WAIT_TICKS.load(Ordering::Acquire) as *mut u64;
                if !frame_arr.is_null() && !wait_arr.is_null() {
                    // SAFETY: both point to the 5-element `[u64; 5]` arrays at `DAT_1475280b0` / `DAT_1475280e0`.
                    unsafe {
                        for i in 0..5 {
                            frame_arr.add(i).write(avg_dt);
                            wait_arr.add(i).write(wait_ticks);
                        }
                    }
                }
            }
        }
        1
    } else {
        FPS_LAST_QPC.store(0, Ordering::Relaxed);
        if attached {
            // SAFETY: `loaded_ptr` points to `DAT_1475280aa`.
            let already_loaded = !loaded_ptr.is_null() && unsafe { *loaded_ptr != 0 };
            if already_loaded {
                let detach_addr = ADDR_DETACH_MOVIE_VIEW.load(Ordering::Acquire);
                let (ui_mgr, mv, layer_ptr) = resolve_movie_view();
                if detach_addr != 0 && !ui_mgr.is_null() && !mv.is_null() && !layer_ptr.is_null() {
                    // SAFETY: `FUN_142a81960(ui_mgr, &layer_id, mv)` detaches the view cleanly.
                    unsafe {
                        let detach: LayerOp = std::mem::transmute(detach_addr);
                        detach(ui_mgr, layer_ptr, mv);
                    }
                }
            }
            FPS_COUNTER_ATTACHED.store(false, Ordering::Release);
        }
        0
    }
}

/// Entitlement override pre-check invoked at the start of `FUN_1422d1520`.
/// Returns `1` to force-grant the entitlement, or `0` to fall through to the
/// title's original entitlement lookup.
pub extern "system" fn entitlement_override(entitlement_hash: u32) -> u8 {
    if !ULTIMATE_EDITION_ENABLED.load(Ordering::Acquire) {
        return 0;
    }
    // Preserve the title's two special-case branches in `FUN_1422d1520`:
    // `0x0b119f6d` (always false) and `-0x690fd11a` (`0x96f02ee6`).
    if entitlement_hash == 0x0b11_9f6d || entitlement_hash == 0x96f0_2ee6 {
        return 0;
    }
    1
}

/// Hook 8a (`+0x42242de`, `call FUN_14014c9a0` inside `FUN_1442240e0`):
/// checks the `ToggleFirstPerson` (`0x5596a781`) input action.
///
/// - When [`FIRST_PERSON_ENABLED`] is `false`, returns `0` so First Person
///   cannot be activated.
/// - When [`FIRST_PERSON_ENABLED`] is `true`, preserves the native `0x5596a781`
///   action and additionally maps a View/Camera button press (`0xbd4a4d8d` /
///   `0xb36375c2`) while already in First Person (`*(mgr + 0x98) == 2`) to exit
///   First Person cleanly back to Third-Person Close (`0`).
///
/// # Safety
/// `arr` must be the valid active-input pointer table passed by `FUN_1442240e0`.
pub unsafe extern "system" fn fp_toggle_input_check(count: u32, arr: *const *const u8, action_hash: u32) -> u8 {
    type HasInputAction = unsafe extern "system" fn(u32, *const *const u8, u32) -> u8;
    let has_action_addr = ADDR_HAS_INPUT_ACTION.load(Ordering::Acquire);
    if has_action_addr == 0 || !FIRST_PERSON_ENABLED.load(Ordering::Acquire) {
        return 0;
    }
    // SAFETY: `has_action_addr` is `FUN_14014c9a0` and `(count, arr)` were
    // loaded directly from `DAT_14a9b3e18 + 0xe94 / +0xe98` by `FUN_1442240e0`.
    unsafe {
        let has_action: HasInputAction = std::mem::transmute(has_action_addr);
        if has_action(count, arr, action_hash) != 0 {
            return 1;
        }
        let mgr = LAST_VIEW_MODE_MGR.load(Ordering::Acquire) as *const u8;
        if !mgr.is_null()
            && mgr.add(0x98).cast::<i32>().read() == 2
            && (has_action(count, arr, ACTION_VIEW_CYCLE_NEXT) != 0
                || has_action(count, arr, ACTION_VIEW_CYCLE_ALT) != 0)
        {
            FP_JUST_EXITED.store(true, Ordering::Release);
            return 1;
        }
    }
    0
}

/// Hook 8b (`+0x42243d9`, `call FUN_1442245c0` inside `FUN_1442240e0`):
/// wraps Third-Person distance cycling (`Close -> Medium -> Far -> [Hood]`).
///
/// - If [`fp_toggle_input_check`] just exited First Person on this frame via
///   the View button, resets to Third-Person Close (`0xac = 0`, `0xd9 = 0`)
///   instead of skipping straight to Medium.
/// - Otherwise runs `FUN_1442245c0(mgr)`; when [`FIRST_PERSON_ENABLED`] is on
///   and the Third-Person cycle wraps back to the beginning, enters First
///   Person (`FUN_145711080(mgr, 2)`) if the native safety guards (`+0xd3`,
///   `+0xde`, `+0xd6`/`+0xa8`) allow it.
///
/// # Safety
/// `mgr` must be the valid `camViewModeManager` singleton passed by `FUN_1442240e0`.
pub unsafe extern "system" fn fp_cycle_view_mode(mgr: *mut u8) {
    type CycleFn = unsafe extern "system" fn(*mut u8);
    type SetModeFn = unsafe extern "system" fn(*mut u8, i32);
    if mgr.is_null() {
        return;
    }
    let cycle_addr = ADDR_CYCLE_VIEW_MODE.load(Ordering::Acquire);
    let set_mode_addr = ADDR_SET_VIEW_MODE.load(Ordering::Acquire);
    if cycle_addr == 0 {
        return;
    }
    // SAFETY: `mgr` is the live `camViewModeManager` (`0x2b95ea5e`), whose
    // fields `+0x98` (mode), `+0xa8`, `+0xac` (distance), `+0xd3`, `+0xd6`,
    // `+0xd9` (hood/close), and `+0xde` are verified against `FUN_1442240e0`.
    unsafe {
        if FP_JUST_EXITED.swap(false, Ordering::AcqRel) {
            mgr.add(0xac).cast::<i32>().write(0);
            mgr.add(0xd9).write(0);
            return;
        }
        let prev_ac = mgr.add(0xac).cast::<i32>().read();
        let prev_d9 = mgr.add(0xd9).read();
        let cycle: CycleFn = std::mem::transmute(cycle_addr);
        cycle(mgr);

        if FIRST_PERSON_ENABLED.load(Ordering::Acquire) && set_mode_addr != 0 {
            let new_ac = mgr.add(0xac).cast::<i32>().read();
            let new_d9 = mgr.add(0xd9).read();
            // In vehicles `FUN_1442245c0` advances Far (ac=2) to Third-Person Hood
            // (ac=3, d9=1) before wrapping to Close (0). Enter normal First Person
            // (`mode = 2`, interior cockpit `0xe7f48565`) directly instead of
            // stopping on Hood cam so vehicles share the same Close -> Med -> Far
            // -> First Person -> Close cycle as on-foot.
            let enter_fp = new_d9 != 0 || prev_d9 != 0 || new_ac <= prev_ac;
            if enter_fp {
                let d3 = mgr.add(0xd3).read();
                let de = mgr.add(0xde).read();
                let d6 = mgr.add(0xd6).read();
                let a8 = mgr.add(0xa8).cast::<i32>().read();
                if d3 == 0 && de == 0 && !(d6 == 1 && a8 == 0) {
                    let set_mode: SetModeFn = std::mem::transmute(set_mode_addr);
                    set_mode(mgr, 2);
                    mgr.add(0xac).cast::<i32>().write(0);
                    mgr.add(0xd9).write(0);
                }
            }
        }
    }
}

/// Hook 8c (`+0x4224467`, `call FUN_144224620` inside `FUN_1442240e0`):
/// runs every gameplay frame on `camViewModeManager` to:
/// 1. Record `LAST_VIEW_MODE_MGR` and clear any stale `FP_JUST_EXITED` flag.
/// 2. Immediately exit First Person (`mode = 0`, `d8 = 1`) if the user toggled
///    **Enable First Person** OFF while in First Person.
/// 3. Temporarily suppress the global metadata disable expression at
///    `*(mgr + 0x30) / *(mgr + 0x38)` while [`FIRST_PERSON_ENABLED`] is on so
///    `FUN_144224620` does not kick First Person back to Third Person, while
///    keeping native temporary-restriction checks (`+0xd3`, `+0xde`, `+0xd6`)
///    and automatic restore (`+0xd4`) completely intact.
///
/// # Safety
/// `mgr` must be the valid `camViewModeManager` singleton passed by `FUN_1442240e0`.
pub unsafe extern "system" fn fp_enforce_restrictions(mgr: *mut u8) {
    type EnforceFn = unsafe extern "system" fn(*mut u8);
    type SetModeFn = unsafe extern "system" fn(*mut u8, i32);
    if mgr.is_null() {
        return;
    }
    LAST_VIEW_MODE_MGR.store(mgr as usize, Ordering::Release);
    FP_JUST_EXITED.store(false, Ordering::Release);

    let enforce_addr = ADDR_ENFORCE_FP.load(Ordering::Acquire);
    let set_mode_addr = ADDR_SET_VIEW_MODE.load(Ordering::Acquire);
    if enforce_addr == 0 {
        return;
    }
    let enabled = FIRST_PERSON_ENABLED.load(Ordering::Acquire);
    // SAFETY: `mgr` is the live `camViewModeManager` (`0x2b95ea5e`); offsets
    // `+0x30`, `+0x38`, `+0x98`, `+0xa8`, `+0xd3`, `+0xd6`, `+0xd8`, `+0xde`
    // match `FUN_144224620` and `FUN_145c18db0`.
    unsafe {
        let enforce: EnforceFn = std::mem::transmute(enforce_addr);
        if !enabled {
            if mgr.add(0x98).cast::<i32>().read() == 2 && set_mode_addr != 0 {
                let set_mode: SetModeFn = std::mem::transmute(set_mode_addr);
                set_mode(mgr, 0);
                mgr.add(0xd8).write(1);
            }
            enforce(mgr);
        } else {
            let meta_expr = mgr.add(0x30).cast::<usize>().read();
            let meta_val_ptr = mgr.add(0x38).cast::<*const u8>().read();
            let meta_disable = if meta_expr != 0 && !meta_val_ptr.is_null() { *meta_val_ptr } else { 0 };
            let d3 = mgr.add(0xd3).read();
            let de = mgr.add(0xde).read();
            let d6 = mgr.add(0xd6).read();
            let a8 = mgr.add(0xa8).cast::<i32>().read();

            // Suppress only the persistent metadata disable flag (`+0x30`/`+0x38`).
            mgr.add(0x30).cast::<usize>().write(0);
            enforce(mgr);
            mgr.add(0x30).cast::<usize>().write(meta_expr);

            let now_fp = mgr.add(0x98).cast::<i32>().read() == 2;
            if now_fp {
                // Keep Third-Person vehicle Hood (`+0xd9`) cleared while First
                // Person is active: `FUN_14510c6b0` (`IsHoodCam`) checks `+0xd9`
                // without checking `mode == 0`, and `FUN_1406de460` can set `+0xd9`
                // on vehicle entry. Also keep `+0xac` within `0..=2` so
                // `FUN_1442240e0`'s validity check does not re-enter Hood.
                if mgr.add(0xd9).read() != 0 {
                    mgr.add(0xd9).write(0);
                }
                if mgr.add(0xac).cast::<i32>().read() > 2 {
                    mgr.add(0xac).cast::<i32>().write(0);
                }
            }

            let was_fp = FP_WAS_ACTIVE.swap(now_fp, Ordering::AcqRel);
            if now_fp || was_fp {
                let in_veh = {
                    let p = ADDR_FOLLOW_VEHICLE_PTR.load(Ordering::Acquire) as *const usize;
                    !p.is_null() && p.read() != 0
                };
                let (cam_dir_bec, cam_hash) = {
                    let p = ADDR_GAMEPLAY_DIRECTOR_PTR.load(Ordering::Acquire) as *const *const u8;
                    let dir = if !p.is_null() { p.read() } else { std::ptr::null() };
                    if dir.is_null() {
                        (0u8, 0u32)
                    } else {
                        let bec = dir.add(0xbec).read();
                        let cam = dir.add(0x910).cast::<*const u8>().read();
                        let hash = if !cam.is_null() {
                            let meta = cam.add(0x10).cast::<*const u8>().read();
                            if !meta.is_null() { meta.add(8).cast::<u32>().read() } else { 0 }
                        } else {
                            0
                        };
                        (bec, hash)
                    }
                };
                let diag_key = (u64::from(now_fp) << 40)
                    | (u64::from(in_veh) << 39)
                    | (u64::from(cam_dir_bec) << 32)
                    | u64::from(cam_hash);
                let prev_diag = FP_LAST_DIAG.swap(diag_key, Ordering::AcqRel);
                if now_fp != was_fp || diag_key != prev_diag {
                    let ac = mgr.add(0xac).cast::<i32>().read();
                    let d9 = mgr.add(0xd9).read();
                    let da = mgr.add(0xda).read();
                    let db = mgr.add(0xdb).read();
                    let dc = mgr.add(0xdc).read();
                    let e6 = mgr.add(0xe6).read();
                    tracing::info!(
                        active = now_fp,
                        in_veh,
                        cam_dir_bec,
                        cam_hash = format_args!("0x{cam_hash:08x}"),
                        ac,
                        d9,
                        da,
                        db,
                        dc,
                        e6,
                        meta_disable,
                        d3,
                        de,
                        d6,
                        a8,
                        "first_person: view mode state changed"
                    );
                }
            }
            return;
        }

        let now_fp = mgr.add(0x98).cast::<i32>().read() == 2;
        FP_WAS_ACTIVE.store(now_fp, Ordering::Release);
        FP_LAST_DIAG.store(0, Ordering::Release);
    }
}

/// Hook 8d (`+0x510c6b0`, `FUN_14510c6b0` `IsHoodCam`):
/// mirrors the native 14-instruction leaf function byte-for-byte, except
/// returning `0` while [`FIRST_PERSON_ENABLED`] is on and First Person
/// (`*(mgr + 0x98) == 2`) is active so vehicle Hood camera rules (`0x6ab000`,
/// gated by `0x76b86933`) never override interior cockpit First Person.
///
/// # Safety
/// `mgr` must be null or a valid `camViewModeManager` (`0x2b95ea5e`).
pub unsafe extern "system" fn fp_is_hood_cam(mgr: *const u8) -> u8 {
    if mgr.is_null() {
        return 0;
    }
    // SAFETY: offsets `+0x98`, `+0xd9`, `+0xdb`, `+0xdc`, `+0xe6`, `+0xe7`
    // match `FUN_14510c6b0` in `game_scarlett_master.exe` 1.0.2.1.
    unsafe {
        if FIRST_PERSON_ENABLED.load(Ordering::Acquire) && mgr.add(0x98).cast::<i32>().read() == 2 {
            return 0;
        }
        if mgr.add(0xdc).read() == 1 {
            return mgr.add(0xdb).read();
        }
        if mgr.add(0xe7).read() != 0 {
            return 0;
        }
        if mgr.add(0xe6).read() != 0 {
            return 1;
        }
        mgr.add(0xd9).read()
    }
}

/// Hook 8e (`+0x427e590`, `FUN_14427e590` `camFirstPersonPositionBehavior`):
/// intercepts the 4-way vehicle/ped attach position switch (`mode = *(meta + 0x1c)`):
/// - `0`: ped head bone (`FUN_14427e850`) — works in BOTH ped-local space
///   (`attach == ped`) and vehicle-local space (`attach == veh`), transforming
///   the driver's live world-space head bone via `FUN_144a20e80` into the
///   vehicle's local frame.
/// - `1`: vehicle interior seat (`FUN_14427e620`, `*(model_info + 0x3b8) + 0x10`)
/// - `2`: vehicle animated seat bone (`FUN_14427ebc0`) — in 1.0.2.1 many cars
///   have unpopulated `FirstPersonSeatOffset` (`[0, 0, 0]`), leaving `mode == 2`
///   at the raw `seat_dside_f` pelvis cushion inside the driver's legs/shorts.
/// - `3`: vehicle Hood (`FUN_14427f020`, `*(model_info + 0x3b8) + 0x20`)
///
/// Whenever `mode == 0` runs, we cache its immutable metadata pointer
/// (`FP_HEAD_META_PTR`, carrying the native ped head/eye bone tag at `+0x20`
/// and eye offset at `+0x40`). Whenever `FIRST_PERSON_ENABLED` is on and a
/// vehicle attach (`mode == 1 | 2 | 3`, `ped != veh`) runs, we evaluate
/// `FUN_14427e850` with the cached ped-head metadata so interior vehicle First
/// Person always sits at the driver's actual eye level in every vehicle.
///
/// # Safety
/// Arguments must be the valid pointers passed by `FUN_14427e020`.
pub unsafe extern "system" fn fp_veh_attach_pos(
    behavior: *mut u8,
    out_pos: *mut [f32; 4],
    ped: *const u8,
    veh: *const u8,
    offset: *mut [f32; 4],
) {
    type AttachOrigFn = unsafe extern "system" fn(*mut u8, *mut [f32; 4], *const u8, *const u8, *mut [f32; 4]);
    type HeadPosFn = unsafe extern "system" fn(*mut u8, *mut [f32; 4], *const u8, *const u8, *mut [f32; 4]);
    type PitchCurveFn = unsafe extern "system" fn(*mut u8, *mut [f32; 4]);

    let (meta, mode) = if !behavior.is_null() {
        // SAFETY: `*(behavior + 0x48)` points to the `0x44c410da` metadata
        // whose attach-mode enum `u32` lives at `+0x1c`.
        unsafe {
            let meta = behavior.add(0x48).cast::<*const u8>().read();
            let mode = if !meta.is_null() { meta.add(0x1c).cast::<u32>().read() } else { u32::MAX };
            (meta, mode)
        }
    } else {
        (std::ptr::null(), u32::MAX)
    };

    // Capture the native on-foot ped-head metadata pointer (`mode == 0`) so
    // vehicle First Person reuses the exact same head/eye bone tag and offset.
    if mode == 0 && !meta.is_null() {
        // SAFETY: `meta` is a valid `0x44c410da` metadata object; `+0x20` is `bone_tag`.
        let bone_tag = unsafe { meta.add(0x20).cast::<u32>().read() };
        if bone_tag != 0 {
            FP_HEAD_META_PTR.store(meta as usize, Ordering::Release);
        }
    }

    let redirect_veh_to_head = matches!(mode, 1..=3)
        && FIRST_PERSON_ENABLED.load(Ordering::Acquire)
        && !out_pos.is_null()
        && !ped.is_null()
        && !veh.is_null()
        && ped != veh;

    if redirect_veh_to_head {
        let head_fn_addr = ADDR_FP_HEAD_POS.load(Ordering::Acquire);
        let pitch_fn_addr = ADDR_FP_PITCH_OFFSET.load(Ordering::Acquire);
        if head_fn_addr != 0 && pitch_fn_addr != 0 {
            let cached_meta = FP_HEAD_META_PTR.load(Ordering::Acquire);
            let head_meta_ptr = if cached_meta != 0 {
                cached_meta as *const u8
            } else {
                std::ptr::addr_of!(FALLBACK_HEAD_META).cast::<u8>()
            };
            // `FUN_14427e850` only reads `*(behavior + 0x48)` (the metadata pointer).
            // Using a stack scratch behavior avoids mutating the title's live object.
            let mut fake_beh = [0usize; 12];
            fake_beh[0x48 / std::mem::size_of::<usize>()] = head_meta_ptr as usize;
            let mut head_pos = [0.0f32; 4];
            let mut head_off = [0.0f32; 4];
            // SAFETY: `head_fn` is `FUN_14427e850` (`case 0` of `FUN_14427e590`).
            // Because `ped != veh`, it takes the `else` branch that evaluates
            // `FUN_144a20e80(ped, bone_tag, ...)` and transforms the driver's
            // world-space head bone into `veh`-local coordinates.
            unsafe {
                let head_fn: HeadPosFn = std::mem::transmute(head_fn_addr);
                head_fn(fake_beh.as_mut_ptr().cast(), &mut head_pos, ped, veh, &mut head_off);
            }
            let valid = head_pos[0].is_finite()
                && head_pos[1].is_finite()
                && head_pos[2].is_finite()
                && (head_pos[0] != 0.0 || head_pos[1] != 0.0 || head_pos[2] != 0.0);
            if valid {
                // SAFETY: writes validated vehicle-local eye coordinates into
                // `*out_pos`, replaces any seat/hood metadata offset with the
                // ped-head eye offset (`*(head_meta + 0x40)`), and applies the
                // pitch-curve helper `FUN_14427f050(behavior, offset)`.
                unsafe {
                    let head_meta_off = head_meta_ptr.add(0x40).cast::<[f32; 4]>().read();
                    out_pos.write(head_pos);
                    if !offset.is_null() {
                        offset.write(head_meta_off);
                    }
                    let pitch_fn: PitchCurveFn = std::mem::transmute(pitch_fn_addr);
                    pitch_fn(behavior, offset);

                    let bit = 1u32 << mode;
                    if (FP_LOGGED_MODES.fetch_or(bit, Ordering::AcqRel) & bit) == 0 {
                        let head_bone = head_meta_ptr.add(0x20).cast::<u32>().read();
                        let orig_bone = if !meta.is_null() { meta.add(0x20).cast::<u32>().read() } else { 0 };
                        let orig_off =
                            if !meta.is_null() { meta.add(0x40).cast::<[f32; 4]>().read() } else { [0.0; 4] };
                        tracing::info!(
                            mode,
                            used_cached_meta = cached_meta != 0,
                            head_bone = format_args!("0x{head_bone:08x}"),
                            orig_bone = format_args!("0x{orig_bone:08x}"),
                            head_pos = ?head_pos,
                            head_meta_off = ?head_meta_off,
                            orig_meta_off = ?orig_off,
                            "first_person: redirected vehicle attach to driver head bone"
                        );
                    }
                }
                return;
            }
        }
    }

    let orig_addr = ADDR_FP_ATTACH_ORIG.load(Ordering::Acquire);
    if orig_addr != 0 {
        // SAFETY: `orig_addr` points to the executable trampoline holding
        // `FP_ATTACH_PROLOGUE` followed by `jmp FUN_14427e590 + 10`.
        unsafe {
            let orig: AttachOrigFn = std::mem::transmute(orig_addr);
            orig(behavior, out_pos, ped, veh, offset);
        }
    }

    if mode < 4 {
        let bit = 1u32 << mode;
        if (FP_LOGGED_MODES.fetch_or(bit, Ordering::AcqRel) & bit) == 0 {
            // SAFETY: diagnostic snapshot of metadata and computed attach position.
            unsafe {
                let bone = if !meta.is_null() { meta.add(0x20).cast::<u32>().read() } else { 0 };
                let m_off = if !meta.is_null() { meta.add(0x40).cast::<[f32; 4]>().read() } else { [0.0; 4] };
                let pos = if !out_pos.is_null() { out_pos.read() } else { [0.0; 4] };
                tracing::info!(
                    mode,
                    bone = format_args!("0x{bone:08x}"),
                    meta_off = ?m_off,
                    pos = ?pos,
                    same_entity = ped == veh,
                    "first_person: observed native attach position mode"
                );
            }
        }
    }
}

/// Per-widget hygiene and hidden-settings unlock callback invoked at the start
/// of `FUN_1423a36d0(widget)`.
///
/// Returns:
/// - `0` to hide the widget immediately (`*(widget + 0x38) = 2`, fn returns `0`).
/// - `1` to continue to the title's normal visibility evaluator.
/// - `2` to force the widget visible & enabled (`*(widget + 0x38) = 0`, fn returns `1`).
///
/// # Safety
/// `widget` must be either null or a valid writable settings widget struct
/// matching the title's `FUN_1423a36d0` layout.
pub unsafe extern "system" fn widget_vis_filter(widget: *mut u8) -> u8 {
    if widget.is_null() {
        return 1;
    }
    // SAFETY: `widget` is the settings item passed to `FUN_1423a36d0`.
    // `+0x40` holds `parMember*` (or NULL); `*(parMember + 8)` holds
    // `parMemberData*`, whose case-sensitive JOAAT field hash is at `+0x18`
    // and whose `parAttributeList*` is at `+0x00`.
    unsafe {
        let par_member = widget.add(0x40).cast::<*const u8>().read();
        let attr_list: *const *const usize = if !par_member.is_null() {
            let member_data = par_member.add(8).cast::<*const u8>().read();
            if !member_data.is_null() {
                let m_hash = member_data.add(0x18).cast::<u32>().read();
                if HIDDEN_MEMBER_HASHES.contains(&m_hash) {
                    widget.add(0x38).write(2);
                    return 0;
                }
                let title_ptr = widget.add(0x1c).cast::<u32>();
                if title_ptr.read() == 0 {
                    for &(target_hash, synth_title, synth_desc) in SYNTH_TITLED_MEMBERS {
                        if m_hash == target_hash {
                            title_ptr.write(synth_title);
                            widget.add(0x20).cast::<u32>().write(synth_desc);
                            break;
                        }
                    }
                }
                member_data.cast::<*const *const usize>().read()
            } else {
                std::ptr::null()
            }
        } else {
            let alt = widget.add(0x48).cast::<*const u8>().read();
            if !alt.is_null() {
                alt.add(0x10).cast::<*const *const usize>().read()
            } else {
                std::ptr::null()
            }
        };

        // Check `DAT_1498cbba0` visibility condition `[en_cond, en_exp, vis_cond, vis_exp]`
        // to unlock console-hidden Mouse (cond 5, exp 1), First-Person (cond 29, exp 1),
        // and in-game HDR toggle (cond 19, exp 1) without hiding Controller items.
        let cond_id_ptr = ADDR_COND_ATTR_ID.load(Ordering::Acquire) as *const u32;
        if !attr_list.is_null() && !cond_id_ptr.is_null() {
            let vtable = *attr_list;
            if !vtable.is_null() {
                let get_attr_addr = *vtable.add(1);
                if get_attr_addr != 0 {
                    type GetAttr = unsafe extern "system" fn(*const *const usize, u32) -> *const [u8; 4];
                    let get_attr: GetAttr = std::mem::transmute(get_attr_addr);
                    let cond_ptr = get_attr(attr_list, *cond_id_ptr);
                    if !cond_ptr.is_null() {
                        let [en_cond, _en_exp, vis_cond, vis_exp] = *cond_ptr;
                        if en_cond == 0 && vis_exp == 1 && matches!(vis_cond, 5 | 19 | 29) {
                            widget.add(0x38).write(0);
                            return 2;
                        }
                    }
                }
            }
        }
    }
    1
}

/// First 8 bytes of `FUN_1437580d0`: `push r15 ; push r14 ; push r13 ; push r12`.
pub const TEXT_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];

/// First 9 bytes of `FUN_1423a36d0`: `push r14 ; push rsi ; push rdi ; push rbx ; sub rsp, 28h`.
pub const VIS_PROLOGUE: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28];

/// First 9 bytes of `FUN_140cabe40`: `push r14 ; push rsi ; push rdi ; push rbx ; sub rsp, 68h`.
pub const FPS_UPDATE_PROLOGUE: [u8; 9] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x68];

/// First 10 bytes of `FUN_1422d1520`: `sub rsp, 28h ; cmp ecx, 0x0b119f6d`.
pub const ENTITLEMENT_PROLOGUE: [u8; 10] = [0x48, 0x83, 0xec, 0x28, 0x81, 0xf9, 0x6d, 0x9f, 0x11, 0x0b];

/// First 10 bytes of `FUN_14427e590`: `push rsi ; push rdi ; sub rsp, 28h ; vxorps xmm0, xmm0, xmm0`.
pub const FP_ATTACH_PROLOGUE: [u8; 10] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0xc5, 0xf8, 0x57, 0xc0];

/// Where all hook sites and runtime helper addresses live in the title image.
pub struct Layout {
    /// Start of the Display tab registration sequence inside `FUN_1423a5590`.
    pub display_setup_at: usize,
    pub display_setup_bytes: &'static [u8],
    /// Offset of the 5-byte `call FUN_1423a5790` inside `display_setup_bytes`.
    pub display_call_offset: usize,
    /// Target of that `call` (`FUN_1423a5790`, register category tab).
    pub register_tab_at: usize,

    /// Central text-entry lookup (`FUN_1437580d0`) and its leading bytes.
    pub text_lookup_at: usize,
    pub text_lookup_head: &'static [u8],

    /// Widget visibility evaluator (`FUN_1423a36d0`) and its leading bytes.
    pub vis_check_at: usize,
    pub vis_check_head: &'static [u8],
    /// Global `DAT_1498cbba0` (visibility condition attribute hash ID).
    pub cond_attr_id_at: usize,

    /// `call FUN_14239e0a0` inside `FUN_14239d470` (Dev tab custom toggles).
    pub dev_count_setup_at: usize,
    pub dev_count_setup_bytes: &'static [u8],
    pub dev_count_call_offset: usize,
    pub count_sections_at: usize,
    pub get_section_at: usize,
    pub grow_vec_at: usize,
    pub toggle_base_ctor_at: usize,
    pub toggle_vt0_at: usize,
    pub toggle_vt1_at: usize,
    pub toggle_vt2_at: usize,
    pub toggle_vt9_at: usize,

    /// Native FPS counter gate (`FUN_140cac030`) and per-frame update (`FUN_140cabe40`).
    pub fps_gate_at: usize,
    pub fps_gate_head: &'static [u8],
    pub fps_update_at: usize,
    pub fps_update_head: &'static [u8],
    pub fps_loaded_flag_at: usize,
    pub fps_layer_id_at: usize,
    pub fps_frame_ticks_at: usize,
    pub fps_wait_ticks_at: usize,
    pub fps_wait_start_at: usize,
    pub fps_wait_end_at: usize,
    pub get_ui_mgr_at: usize,
    pub get_movie_view_at: usize,
    pub attach_movie_view_at: usize,
    pub detach_movie_view_at: usize,

    /// Ultimate Edition / DLC entitlement check (`FUN_1422d1520`).
    pub entitlement_at: usize,
    pub entitlement_head: &'static [u8],

    /// Pause Menu `ExitGameVisible` call (`call FUN_1423ad380` inside `FUN_142356b70`).
    pub exit_game_setup_at: usize,
    pub exit_game_setup_bytes: &'static [u8],
    pub exit_game_call_offset: usize,
    pub set_exit_game_visible_at: usize,

    /// First-Person view-mode hooks inside `FUN_1442240e0` (`camViewModeManager::Update`).
    pub fp_input_setup_at: usize,
    pub fp_input_setup_bytes: &'static [u8],
    pub fp_input_call_offset: usize,
    pub has_input_action_at: usize,
    pub fp_cycle_setup_at: usize,
    pub fp_cycle_setup_bytes: &'static [u8],
    pub fp_cycle_call_offset: usize,
    pub cycle_view_mode_at: usize,
    pub fp_enforce_setup_at: usize,
    pub fp_enforce_setup_bytes: &'static [u8],
    pub fp_enforce_call_offset: usize,
    pub enforce_fp_at: usize,
    pub set_view_mode_at: usize,
    /// Global `DAT_1499fece8` (`camGameplayDirector*`) and `DAT_1498c16c0` (current follow vehicle).
    pub gameplay_director_ptr_at: usize,
    pub follow_vehicle_ptr_at: usize,
    /// `FUN_14510c6b0` (`IsHoodCam`) leaf function and its verified bytes.
    pub is_hood_cam_at: usize,
    pub is_hood_cam_head: &'static [u8],
    /// `FUN_14427e590` (`camFirstPersonPositionBehavior` attach switch) and its
    /// ped-head (`FUN_14427e850`) + pitch curve (`FUN_14427f050`) helpers.
    pub fp_attach_pos_at: usize,
    pub fp_attach_pos_head: &'static [u8],
    pub fp_head_pos_at: usize,
    pub fp_pitch_offset_at: usize,
}

/// `game_scarlett_master.exe` 1.0.2.1.
pub const TITLE: Layout = Layout {
    // 1423a5647: Display tab registration -> call +0x23a5790
    display_setup_at: 0x23a_5647,
    display_setup_bytes: &[
        0x48, 0x8d, 0x54, 0x24, 0x44, 0x48, 0x89, 0xf1, 0x41, 0xb8, 0x47, 0x2a, 0xd8, 0x17, 0x41, 0xb9, 0x17, 0xa7, 0x99, 0xc3,
        0x89, 0x7c, 0x24, 0x20, 0xc7, 0x02, 0xf1, 0x18, 0xb1, 0x8c, 0xe8, 0x26, 0x01, 0x00, 0x00,
    ],
    display_call_offset: 30,
    register_tab_at: 0x23a_5790,

    // 1437580d0: TEXT_PROLOGUE ; push rsi/rdi/rbp/rbx ; sub rsp, 78h ; vmovdqa [rsp+60h], xmm6
    text_lookup_at: 0x375_80d0,
    text_lookup_head: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x78, 0xc5, 0xf9, 0x7f, 0x74,
        0x24, 0x60,
    ],

    // 1423a36d0: VIS_PROLOGUE ; mov rax, [rcx+40h] ; mov rsi, rcx ; test rax, rax ; jz +9
    vis_check_at: 0x23a_36d0,
    vis_check_head: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x41, 0x40, 0x48, 0x89, 0xce, 0x48, 0x85, 0xc0, 0x74,
        0x09,
    ],
    cond_attr_id_at: 0x98c_bba0,

    // 14239d627: lea rdx, [rsp+34h] ; mov rcx, rsi ; mov [rdx], ebp ; call +0x239e0a0
    dev_count_setup_at: 0x239_d627,
    dev_count_setup_bytes: &[
        0x48, 0x8d, 0x54, 0x24, 0x34, 0x48, 0x89, 0xf1, 0x89, 0x2a, 0xe8, 0x6a, 0x0a, 0x00, 0x00,
    ],
    dev_count_call_offset: 10,
    count_sections_at: 0x239_e0a0,
    get_section_at: 0x239_e120,
    grow_vec_at: 0x22b_e480,
    toggle_base_ctor_at: 0x239_ef50,
    toggle_vt0_at: 0x61c_5f50,
    toggle_vt1_at: 0x61c_5df0,
    toggle_vt2_at: 0x61c_5e20,
    toggle_vt9_at: 0x61c_5fa0,

    // 140cac030: sub rsp, 28h ; cmp byte [rip+...], 0 ; jz +0xb ; mov al, [rip+...] ; add rsp, 28h ; ret
    fps_gate_at: 0x0ca_c030,
    fps_gate_head: &[
        0x48, 0x83, 0xec, 0x28, 0x80, 0x3d, 0x6e, 0xc0, 0x87, 0x06, 0x00, 0x74, 0x0b, 0x8a, 0x05, 0x65, 0xc0, 0x87, 0x06, 0x48,
        0x83, 0xc4, 0x28, 0xc3,
    ],
    // 140cabe40: FPS_UPDATE_PROLOGUE ; vmovaps [rsp+50h], xmm7 ; vmovaps [rsp+40h], xmm6 ; mov rsi, rcx
    fps_update_at: 0x0ca_be40,
    fps_update_head: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x68, 0xc5, 0xf8, 0x29, 0x7c, 0x24, 0x50, 0xc5, 0xf8, 0x29, 0x74, 0x24,
        0x40, 0x48, 0x89, 0xce,
    ],
    fps_loaded_flag_at: 0x752_80aa,
    fps_layer_id_at: 0x688_53f0,
    fps_frame_ticks_at: 0x752_80b0,
    fps_wait_ticks_at: 0x752_80e0,
    fps_wait_start_at: 0xa21_0d98,
    fps_wait_end_at: 0xa21_0da0,
    get_ui_mgr_at: 0x114_07a0,
    get_movie_view_at: 0x225_9650,
    attach_movie_view_at: 0x5a3_55b0,
    detach_movie_view_at: 0x2a8_1960,

    // 1422d1520: ENTITLEMENT_PROLOGUE ; jz +1ch ; mov r8d, ecx ; cmp ecx, 0x96f02ee6 ; jnz +15h
    entitlement_at: 0x22d_1520,
    entitlement_head: &[
        0x48, 0x83, 0xec, 0x28, 0x81, 0xf9, 0x6d, 0x9f, 0x11, 0x0b, 0x74, 0x1c, 0x41, 0x89, 0xc8, 0x81, 0xf9, 0xe6, 0x2e, 0xf0,
        0x96, 0x75, 0x15,
    ],

    // 142356cbf: mov rcx, rsi ; mov edx, r14d ; call +0x23ad380 (SetExitGameVisible) ; call +0x4ec8b40
    exit_game_setup_at: 0x235_6cbf,
    exit_game_setup_bytes: &[
        0x48, 0x89, 0xf1, 0x44, 0x89, 0xf2, 0xe8, 0xb6, 0x66, 0x05, 0x00, 0xe8, 0x71, 0x1e, 0xb7, 0x02,
    ],
    exit_game_call_offset: 6,
    set_exit_game_visible_at: 0x23a_d380,

    // 1442242c6: mov r8d, 0x5596a781 ; mov edi, [rax+e94h] ; mov rbx, [rax+e98h] ; mov ecx, edi ; mov rdx, rbx ; call +0x014c9a0
    fp_input_setup_at: 0x422_42c6,
    fp_input_setup_bytes: &[
        0x41, 0xb8, 0x81, 0xa7, 0x96, 0x55, 0x8b, 0xb8, 0x94, 0x0e, 0x00, 0x00, 0x48, 0x8b, 0x98, 0x98, 0x0e, 0x00, 0x00, 0x89,
        0xf9, 0x48, 0x89, 0xda, 0xe8, 0xbd, 0x86, 0xf2, 0xfb,
    ],
    fp_input_call_offset: 24,
    has_input_action_at: 0x014_c9a0,

    // 1442243cd: cmp dword [rsi+98h], 0 ; jnz +0fh ; mov rcx, rsi ; call +0x42245c0 ; mov byte [rsi+d4h], 0
    fp_cycle_setup_at: 0x422_43cd,
    fp_cycle_setup_bytes: &[
        0x83, 0xbe, 0x98, 0x00, 0x00, 0x00, 0x00, 0x75, 0x0f, 0x48, 0x89, 0xf1, 0xe8, 0xe2, 0x01, 0x00, 0x00, 0xc6, 0x86, 0xd4,
        0x00, 0x00, 0x00, 0x00,
    ],
    fp_cycle_call_offset: 12,
    cycle_view_mode_at: 0x422_45c0,

    // 14422445c: mov rcx, rsi ; call +0x20b96e0 ; mov rcx, rsi ; call +0x4224620 ; mov rcx, rsi ; call +0x0ae2580
    fp_enforce_setup_at: 0x422_445c,
    fp_enforce_setup_bytes: &[
        0x48, 0x89, 0xf1, 0xe8, 0x7c, 0x52, 0xe9, 0xfd, 0x48, 0x89, 0xf1, 0xe8, 0xb4, 0x01, 0x00, 0x00, 0x48, 0x89, 0xf1, 0xe8,
        0x0c, 0xe1, 0x8b, 0xfc,
    ],
    fp_enforce_call_offset: 11,
    enforce_fp_at: 0x422_4620,
    set_view_mode_at: 0x571_1080,
    gameplay_director_ptr_at: 0x99f_ece8,
    follow_vehicle_ptr_at: 0x98c_16c0,

    // 14510c6b0: complete 49-byte `IsHoodCam` leaf function (reads +dc/+db/+e7/+e6/+d9).
    is_hood_cam_at: 0x510_c6b0,
    is_hood_cam_head: &[
        0x80, 0xb9, 0xdc, 0x00, 0x00, 0x00, 0x01, 0x74, 0x1c, 0x80, 0xb9, 0xe7, 0x00, 0x00, 0x00, 0x00, 0x75, 0x10, 0x80, 0xb9,
        0xe6, 0x00, 0x00, 0x00, 0x00, 0x75, 0x12, 0x8a, 0x81, 0xd9, 0x00, 0x00, 0x00, 0xc3, 0x31, 0xc0, 0xc3, 0x8a, 0x81, 0xdb,
        0x00, 0x00, 0x00, 0xeb, 0xf4, 0xb0, 0x01, 0xeb, 0xf0,
    ],

    // 14427e590: FP_ATTACH_PROLOGUE ; mov rdi, [rsp+60h] ; mov rsi, rcx ; vmovaps [rdx], xmm0 ; mov rax, [rcx+48h]
    fp_attach_pos_at: 0x427_e590,
    fp_attach_pos_head: &[
        0x56, 0x57, 0x48, 0x83, 0xec, 0x28, 0xc5, 0xf8, 0x57, 0xc0, 0x48, 0x8b, 0x7c, 0x24, 0x60, 0x48, 0x89, 0xce, 0xc5, 0xf8,
        0x29, 0x02, 0x48, 0x8b,
    ],
    fp_head_pos_at: 0x427_e850,
    fp_pitch_offset_at: 0x427_f050,
};

fn rel(end: usize, to: usize) -> Option<[u8; 4]> {
    Some(i32::try_from(to as i64 - end as i64).ok()?.to_le_bytes())
}

/// Stub for Hook 1 (tab registration): forwards the Display tab call to
/// `register_tab`, then immediately registers **Graphics** and **Dev**.
fn tab_stub(stub: usize, register_tab: usize) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(128);
    // push rbx ; sub rsp, 30h ; mov rbx, rcx
    code.extend([0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xcb]);
    // mov dword [rsp+20h], LAYOUT_DEFAULT ; call register_tab (Display)
    code.extend([0xc7, 0x44, 0x24, 0x20]);
    code.extend(LAYOUT_DEFAULT.to_le_bytes());
    code.push(0xe8);
    code.extend(rel(stub + code.len() + 4, register_tab)?);

    // Register Graphics and Dev tabs right after Display.
    for (cat_id, name_hash, title_hash) in [
        (CAT_GRAPHICS, NAME_GRAPHICS, TITLE_GRAPHICS),
        (CAT_DEV, NAME_DEV, SYNTH_TITLE_DEV),
    ] {
        // mov dword [rsp+28h], cat_id
        code.extend([0xc7, 0x44, 0x24, 0x28]);
        code.extend(cat_id.to_le_bytes());
        // mov rcx, rbx ; lea rdx, [rsp+28h]
        code.extend([0x48, 0x89, 0xd9, 0x48, 0x8d, 0x54, 0x24, 0x28]);
        // mov r8d, name_hash
        code.extend([0x41, 0xb8]);
        code.extend(name_hash.to_le_bytes());
        // mov r9d, title_hash
        code.extend([0x41, 0xb9]);
        code.extend(title_hash.to_le_bytes());
        // mov dword [rsp+20h], LAYOUT_DEFAULT
        code.extend([0xc7, 0x44, 0x24, 0x20]);
        code.extend(LAYOUT_DEFAULT.to_le_bytes());
        // call register_tab
        code.push(0xe8);
        code.extend(rel(stub + code.len() + 4, register_tab)?);
    }

    // add rsp, 30h ; pop rbx ; ret
    code.extend([0x48, 0x83, 0xc4, 0x30, 0x5b, 0xc3]);
    Some(code)
}

/// Stub for Hook 2 (text fallback): calls the original `FUN_1437580d0` via a
/// trampoline placed right after the wrapper; if it returns `NULL`, calls
/// `fallback(hash)`.
fn text_stub(stub: usize, text_lookup: usize, fallback: usize) -> Option<Vec<u8>> {
    const TRAMP_OFF: usize = 40;
    let mut code = Vec::with_capacity(64);
    code.extend([0x53, 0x48, 0x83, 0xec, 0x20, 0x89, 0xd3, 0xe8]);
    code.extend(((TRAMP_OFF - 12) as i32).to_le_bytes());
    code.extend([0x48, 0x85, 0xc0, 0x75, 0x0e, 0x89, 0xd9, 0x48, 0xb8]);
    code.extend((fallback as u64).to_le_bytes());
    code.extend([0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3, 0x90, 0x90, 0x90]);
    debug_assert_eq!(code.len(), TRAMP_OFF);
    code.extend(TEXT_PROLOGUE);
    code.push(0xe9);
    let end = stub + code.len() + 4;
    code.extend(rel(end, text_lookup + TEXT_PROLOGUE.len())?);
    Some(code)
}

/// Stub for Hook 3 (widget hygiene + hidden settings unlock): calls
/// `filter(widget)`:
/// - `0` -> returns `0` (hidden)
/// - `2` -> returns `1` (forced visible & enabled)
/// - `1` -> runs [`VIS_PROLOGUE`] and jumps into `FUN_1423a36d0 + 9`.
fn vis_stub(stub: usize, vis_check: usize, filter: usize) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(64);
    // push rcx ; sub rsp, 20h ; mov rax, filter ; call rax ; add rsp, 20h ; pop rcx
    code.extend([0x51, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8]);
    code.extend((filter as u64).to_le_bytes());
    code.extend([0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0x59]);
    // test al, al ; jnz +3 ; xor eax, eax ; ret
    code.extend([0x84, 0xc0, 0x75, 0x03, 0x31, 0xc0, 0xc3]);
    // cmp al, 2 ; jne +6 ; mov eax, 1 ; ret
    code.extend([0x3c, 0x02, 0x75, 0x06, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
    code.extend(VIS_PROLOGUE);
    code.push(0xe9);
    let end = stub + code.len() + 4;
    code.extend(rel(end, vis_check + VIS_PROLOGUE.len())?);
    Some(code)
}

/// Stub for Hook 4 (Dev tab custom toggles) and Hook 5a (FPS gate): direct
/// absolute jump to a Rust `extern "system"` function.
fn abs_jmp_stub(target: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(16);
    // mov rax, target ; jmp rax
    code.extend([0x48, 0xb8]);
    code.extend((target as u64).to_le_bytes());
    code.extend([0xff, 0xe0]);
    code
}

/// Stub for Hook 5b (FPS per-frame update): calls `pre_update(rcx)`; if it
/// returns `0`, returns immediately; otherwise executes [`FPS_UPDATE_PROLOGUE`]
/// and jumps to `fps_update + 9`.
fn fps_update_stub(stub: usize, fps_update: usize, pre_update: usize) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(64);
    // push rcx ; sub rsp, 20h ; mov rax, pre_update ; call rax ; add rsp, 20h ; pop rcx
    code.extend([0x51, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8]);
    code.extend((pre_update as u64).to_le_bytes());
    code.extend([0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0x59]);
    // test al, al ; jnz +1 ; ret
    code.extend([0x84, 0xc0, 0x75, 0x01, 0xc3]);
    code.extend(FPS_UPDATE_PROLOGUE);
    code.push(0xe9);
    let end = stub + code.len() + 4;
    code.extend(rel(end, fps_update + FPS_UPDATE_PROLOGUE.len())?);
    Some(code)
}

/// Stub for Hook 6 (Ultimate Edition entitlement override): calls
/// `override_fn(ecx)`; if it returns non-zero, returns `1`; otherwise runs
/// [`ENTITLEMENT_PROLOGUE`] and jumps to `entitlement + 10`.
fn entitlement_stub(stub: usize, entitlement: usize, override_fn: usize) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(64);
    // push rcx ; sub rsp, 20h ; mov rax, override_fn ; call rax ; add rsp, 20h ; pop rcx
    code.extend([0x51, 0x48, 0x83, 0xec, 0x20, 0x48, 0xb8]);
    code.extend((override_fn as u64).to_le_bytes());
    code.extend([0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0x59]);
    // test al, al ; jz +6 ; mov eax, 1 ; ret
    code.extend([0x84, 0xc0, 0x74, 0x06, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3]);
    code.extend(ENTITLEMENT_PROLOGUE);
    code.push(0xe9);
    let end = stub + code.len() + 4;
    code.extend(rel(end, entitlement + ENTITLEMENT_PROLOGUE.len())?);
    Some(code)
}

/// Stub for Hook 7 (Pause Menu Exit Game): forces `dl = 1` and jumps to
/// `SetExitGameVisible` (`FUN_1423ad390`).
fn exit_game_stub(stub: usize, set_exit_game_visible: usize) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(16);
    // mov edx, 1 ; jmp set_exit_game_visible
    code.extend([0xba, 0x01, 0x00, 0x00, 0x00, 0xe9]);
    let end = stub + code.len() + 4;
    code.extend(rel(end, set_exit_game_visible)?);
    Some(code)
}

/// Offset of the original-prologue trampoline inside [`fp_attach_stub`].
const FP_ATTACH_TRAMP_OFF: usize = 16;

/// Stub for Hook 8e (`FUN_14427e590`): jumps directly to `handler` at offset 0,
/// and places a Win64-callable trampoline (`FP_ATTACH_PROLOGUE` + `jmp +10`) at
/// [`FP_ATTACH_TRAMP_OFF`] so `handler` can invoke the original function.
fn fp_attach_stub(stub: usize, fp_attach_pos: usize, handler: usize) -> Option<Vec<u8>> {
    let mut code = Vec::with_capacity(32);
    // 0..12: mov rax, handler ; jmp rax
    code.extend([0x48, 0xb8]);
    code.extend((handler as u64).to_le_bytes());
    code.extend([0xff, 0xe0, 0x90, 0x90, 0x90, 0x90]);
    debug_assert_eq!(code.len(), FP_ATTACH_TRAMP_OFF);
    // 16..31: FP_ATTACH_PROLOGUE (10 bytes) + jmp rel32 (fp_attach_pos + 10)
    code.extend(FP_ATTACH_PROLOGUE);
    code.push(0xe9);
    let end = stub + code.len() + 4;
    code.extend(rel(end, fp_attach_pos + FP_ATTACH_PROLOGUE.len())?);
    Some(code)
}

fn check_rel_call(setup_at: usize, setup_bytes: &[u8], call_off: usize, target_at: usize) -> bool {
    if call_off + 5 > setup_bytes.len() || setup_bytes[call_off] != 0xe8 {
        return false;
    }
    let disp = i32::from_le_bytes(setup_bytes[call_off + 1..call_off + 5].try_into().unwrap_or_default());
    (setup_at + call_off + 5) as i64 + i64::from(disp) == target_at as i64
}

/// Applies all native Settings / Dev / FPS Counter / Ultimate Edition / Exit
/// Game hooks to the image of `size` bytes at `base`.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, layout: &Layout) -> Patched {
    use crate::constant_ring::{matches, write_code};

    if !check_rel_call(layout.display_setup_at, layout.display_setup_bytes, layout.display_call_offset, layout.register_tab_at)
        || !check_rel_call(
            layout.dev_count_setup_at,
            layout.dev_count_setup_bytes,
            layout.dev_count_call_offset,
            layout.count_sections_at,
        )
        || !check_rel_call(
            layout.exit_game_setup_at,
            layout.exit_game_setup_bytes,
            layout.exit_game_call_offset,
            layout.set_exit_game_visible_at,
        )
        || !check_rel_call(
            layout.fp_input_setup_at,
            layout.fp_input_setup_bytes,
            layout.fp_input_call_offset,
            layout.has_input_action_at,
        )
        || !check_rel_call(
            layout.fp_cycle_setup_at,
            layout.fp_cycle_setup_bytes,
            layout.fp_cycle_call_offset,
            layout.cycle_view_mode_at,
        )
        || !check_rel_call(
            layout.fp_enforce_setup_at,
            layout.fp_enforce_setup_bytes,
            layout.fp_enforce_call_offset,
            layout.enforce_fp_at,
        )
        || !layout.text_lookup_head.starts_with(&TEXT_PROLOGUE)
        || !layout.vis_check_head.starts_with(&VIS_PROLOGUE)
        || !layout.fps_update_head.starts_with(&FPS_UPDATE_PROLOGUE)
        || !layout.entitlement_head.starts_with(&ENTITLEMENT_PROLOGUE)
        || !layout.fp_attach_pos_head.starts_with(&FP_ATTACH_PROLOGUE)
        || layout.fps_gate_head.len() < 5
        || layout.is_hood_cam_head.len() < 7
    {
        return Patched::Failed("the layout's sites do not match the expected instructions");
    }

    // Verify every single site before mutating any code or runtime state.
    // SAFETY: as the caller says.
    let same = unsafe {
        [
            matches(base, size, layout.display_setup_at, layout.display_setup_bytes),
            matches(base, size, layout.text_lookup_at, layout.text_lookup_head),
            matches(base, size, layout.vis_check_at, layout.vis_check_head),
            matches(base, size, layout.dev_count_setup_at, layout.dev_count_setup_bytes),
            matches(base, size, layout.fps_gate_at, layout.fps_gate_head),
            matches(base, size, layout.fps_update_at, layout.fps_update_head),
            matches(base, size, layout.entitlement_at, layout.entitlement_head),
            matches(base, size, layout.exit_game_setup_at, layout.exit_game_setup_bytes),
            matches(base, size, layout.fp_input_setup_at, layout.fp_input_setup_bytes),
            matches(base, size, layout.fp_cycle_setup_at, layout.fp_cycle_setup_bytes),
            matches(base, size, layout.fp_enforce_setup_at, layout.fp_enforce_setup_bytes),
            matches(base, size, layout.is_hood_cam_at, layout.is_hood_cam_head),
            matches(base, size, layout.fp_attach_pos_at, layout.fp_attach_pos_head),
        ]
    };
    for s in same {
        match s {
            Err(why) => return Patched::Failed(why),
            Ok(false) => return Patched::Differs,
            Ok(true) => {}
        }
    }

    // Bounds-check the vtables we will clone for custom toggle widgets.
    if layout.toggle_vt0_at.saturating_add(VT0_SLOTS * 8) > size
        || layout.toggle_vt9_at.saturating_add(VT9_SLOTS * 8) > size
    {
        return Patched::Failed("toggle vtables fall outside the image");
    }

    let display_call_site = base + layout.display_setup_at + layout.display_call_offset;
    let register_tab = base + layout.register_tab_at;
    let text_lookup = base + layout.text_lookup_at;
    let vis_check = base + layout.vis_check_at;
    let dev_count_call_site = base + layout.dev_count_setup_at + layout.dev_count_call_offset;
    let fps_gate = base + layout.fps_gate_at;
    let fps_update = base + layout.fps_update_at;
    let entitlement = base + layout.entitlement_at;
    let exit_game_call_site = base + layout.exit_game_setup_at + layout.exit_game_call_offset;
    let set_exit_game_visible = base + layout.set_exit_game_visible_at;
    let fp_input_call_site = base + layout.fp_input_setup_at + layout.fp_input_call_offset;
    let fp_cycle_call_site = base + layout.fp_cycle_setup_at + layout.fp_cycle_call_offset;
    let fp_enforce_call_site = base + layout.fp_enforce_setup_at + layout.fp_enforce_call_offset;
    let is_hood_cam = base + layout.is_hood_cam_at;
    let fp_attach_pos = base + layout.fp_attach_pos_at;

    let Some(stubs) = crate::console_insn::near(display_call_site) else {
        return Patched::Failed("no room for code near the title's");
    };

    let mut cursor = stubs;
    let advance = |cursor: &mut usize, bytes: &[u8]| -> usize {
        let at = *cursor;
        *cursor += bytes.len().next_multiple_of(16);
        at
    };

    let Some(tab_code) = tab_stub(cursor, register_tab) else {
        return Patched::Failed("tab stub out of reach");
    };
    let tab_stub_at = advance(&mut cursor, &tab_code);

    let fallback_fn: extern "system" fn(u32) -> *const u8 = text_entry_fallback;
    let Some(text_code) = text_stub(cursor, text_lookup, fallback_fn as usize) else {
        return Patched::Failed("text stub out of reach");
    };
    let text_stub_at = advance(&mut cursor, &text_code);

    let filter_fn: unsafe extern "system" fn(*mut u8) -> u8 = widget_vis_filter;
    let Some(vis_code) = vis_stub(cursor, vis_check, filter_fn as usize) else {
        return Patched::Failed("vis stub out of reach");
    };
    let vis_stub_at = advance(&mut cursor, &vis_code);

    let dev_fn: unsafe extern "system" fn(*mut u8, *mut i32) -> i32 = dev_tab_populate_and_count;
    let dev_code = abs_jmp_stub(dev_fn as usize);
    let dev_stub_at = advance(&mut cursor, &dev_code);

    let gate_fn: extern "system" fn() -> u8 = fps_counter_gate;
    let gate_code = abs_jmp_stub(gate_fn as usize);
    let gate_stub_at = advance(&mut cursor, &gate_code);

    let pre_fps_fn: unsafe extern "system" fn(*mut u8) -> u8 = fps_counter_pre_update;
    let Some(fps_upd_code) = fps_update_stub(cursor, fps_update, pre_fps_fn as usize) else {
        return Patched::Failed("fps update stub out of reach");
    };
    let fps_upd_stub_at = advance(&mut cursor, &fps_upd_code);

    let ent_fn: extern "system" fn(u32) -> u8 = entitlement_override;
    let Some(ent_code) = entitlement_stub(cursor, entitlement, ent_fn as usize) else {
        return Patched::Failed("entitlement stub out of reach");
    };
    let ent_stub_at = advance(&mut cursor, &ent_code);

    let Some(exit_code) = exit_game_stub(cursor, set_exit_game_visible) else {
        return Patched::Failed("exit game stub out of reach");
    };
    let exit_stub_at = advance(&mut cursor, &exit_code);

    let fp_in_fn: unsafe extern "system" fn(u32, *const *const u8, u32) -> u8 = fp_toggle_input_check;
    let fp_in_code = abs_jmp_stub(fp_in_fn as usize);
    let fp_in_stub_at = advance(&mut cursor, &fp_in_code);

    let fp_cyc_fn: unsafe extern "system" fn(*mut u8) = fp_cycle_view_mode;
    let fp_cyc_code = abs_jmp_stub(fp_cyc_fn as usize);
    let fp_cyc_stub_at = advance(&mut cursor, &fp_cyc_code);

    let fp_enf_fn: unsafe extern "system" fn(*mut u8) = fp_enforce_restrictions;
    let fp_enf_code = abs_jmp_stub(fp_enf_fn as usize);
    let fp_enf_stub_at = advance(&mut cursor, &fp_enf_code);

    let fp_hood_fn: unsafe extern "system" fn(*const u8) -> u8 = fp_is_hood_cam;
    let fp_hood_code = abs_jmp_stub(fp_hood_fn as usize);
    let fp_hood_stub_at = advance(&mut cursor, &fp_hood_code);

    let fp_att_fn: unsafe extern "system" fn(*mut u8, *mut [f32; 4], *const u8, *const u8, *mut [f32; 4]) =
        fp_veh_attach_pos;
    let Some(fp_att_code) = fp_attach_stub(cursor, fp_attach_pos, fp_att_fn as usize) else {
        return Patched::Failed("fp attach stub out of reach");
    };
    let fp_att_stub_at = advance(&mut cursor, &fp_att_code);

    if cursor - stubs > 0x1000 {
        return Patched::Failed("stub page overflow");
    }

    let (
        Some(to_tab),
        Some(to_text),
        Some(to_vis),
        Some(to_dev),
        Some(to_gate),
        Some(to_fps_upd),
        Some(to_ent),
        Some(to_exit),
        Some(to_fp_in),
        Some(to_fp_cyc),
        Some(to_fp_enf),
        Some(to_fp_hood),
        Some(to_fp_att),
    ) = (
        rel(display_call_site + 5, tab_stub_at),
        rel(text_lookup + 5, text_stub_at),
        rel(vis_check + 5, vis_stub_at),
        rel(dev_count_call_site + 5, dev_stub_at),
        rel(fps_gate + 5, gate_stub_at),
        rel(fps_update + 5, fps_upd_stub_at),
        rel(entitlement + 5, ent_stub_at),
        rel(exit_game_call_site + 5, exit_stub_at),
        rel(fp_input_call_site + 5, fp_in_stub_at),
        rel(fp_cycle_call_site + 5, fp_cyc_stub_at),
        rel(fp_enforce_call_site + 5, fp_enf_stub_at),
        rel(is_hood_cam + 5, fp_hood_stub_at),
        rel(fp_attach_pos + 5, fp_att_stub_at),
    ) else {
        return Patched::Failed("site jump out of reach");
    };

    // Populate runtime helper pointers and clone toggle widget vtables.
    TITLE_BASE.store(base, Ordering::Release);
    ADDR_COND_ATTR_ID.store(if layout.cond_attr_id_at != 0 { base + layout.cond_attr_id_at } else { 0 }, Ordering::Release);
    ADDR_FPS_LOADED_FLAG.store(base + layout.fps_loaded_flag_at, Ordering::Release);
    ADDR_FPS_LAYER_ID.store(base + layout.fps_layer_id_at, Ordering::Release);
    ADDR_FPS_FRAME_TICKS.store(base + layout.fps_frame_ticks_at, Ordering::Release);
    ADDR_FPS_WAIT_TICKS.store(base + layout.fps_wait_ticks_at, Ordering::Release);
    ADDR_FPS_WAIT_START.store(base + layout.fps_wait_start_at, Ordering::Release);
    ADDR_FPS_WAIT_END.store(base + layout.fps_wait_end_at, Ordering::Release);
    ADDR_GET_UI_MGR.store(base + layout.get_ui_mgr_at, Ordering::Release);
    ADDR_GET_MOVIE_VIEW.store(base + layout.get_movie_view_at, Ordering::Release);
    ADDR_ATTACH_MOVIE_VIEW.store(base + layout.attach_movie_view_at, Ordering::Release);
    ADDR_DETACH_MOVIE_VIEW.store(base + layout.detach_movie_view_at, Ordering::Release);
    ADDR_COUNT_SECTIONS.store(base + layout.count_sections_at, Ordering::Release);
    ADDR_GET_SECTION.store(base + layout.get_section_at, Ordering::Release);
    ADDR_GROW_VEC.store(base + layout.grow_vec_at, Ordering::Release);
    ADDR_TOGGLE_BASE_CTOR.store(base + layout.toggle_base_ctor_at, Ordering::Release);
    ADDR_TOGGLE_VT1.store(base + layout.toggle_vt1_at, Ordering::Release);
    ADDR_TOGGLE_VT2.store(base + layout.toggle_vt2_at, Ordering::Release);
    ADDR_HAS_INPUT_ACTION.store(base + layout.has_input_action_at, Ordering::Release);
    ADDR_CYCLE_VIEW_MODE.store(base + layout.cycle_view_mode_at, Ordering::Release);
    ADDR_ENFORCE_FP.store(base + layout.enforce_fp_at, Ordering::Release);
    ADDR_SET_VIEW_MODE.store(base + layout.set_view_mode_at, Ordering::Release);
    ADDR_GAMEPLAY_DIRECTOR_PTR.store(
        if layout.gameplay_director_ptr_at != 0 { base + layout.gameplay_director_ptr_at } else { 0 },
        Ordering::Release,
    );
    ADDR_FOLLOW_VEHICLE_PTR.store(
        if layout.follow_vehicle_ptr_at != 0 { base + layout.follow_vehicle_ptr_at } else { 0 },
        Ordering::Release,
    );
    ADDR_FP_ATTACH_ORIG.store(fp_att_stub_at + FP_ATTACH_TRAMP_OFF, Ordering::Release);
    ADDR_FP_HEAD_POS.store(base + layout.fp_head_pos_at, Ordering::Release);
    ADDR_FP_PITCH_OFFSET.store(base + layout.fp_pitch_offset_at, Ordering::Release);
    LAST_VIEW_MODE_MGR.store(0, Ordering::Release);
    FP_JUST_EXITED.store(false, Ordering::Release);
    FP_WAS_ACTIVE.store(false, Ordering::Release);
    FP_LAST_DIAG.store(0, Ordering::Release);
    FP_LOGGED_MODES.store(0, Ordering::Release);
    FP_HEAD_META_PTR.store(0, Ordering::Release);
    FPS_COUNTER_ATTACHED.store(false, Ordering::Release);
    FPS_LAST_QPC.store(0, Ordering::Relaxed);
    for entry in &FPS_RING_DT {
        entry.store(0, Ordering::Relaxed);
    }

    // SAFETY: bounds-checked above; image stays mapped for process lifetime.
    unsafe {
        let src_vt0 = (base + layout.toggle_vt0_at) as *const usize;
        for (i, slot) in CUSTOM_VT0.iter().enumerate() {
            slot.store(*src_vt0.add(i), Ordering::Release);
        }
        let dtor0: extern "system" fn(*mut u8, i32) -> *mut u8 = custom_toggle_dtor_vt0;
        let vis0: extern "system" fn(*mut u8) -> u32 = custom_toggle_is_visible;
        CUSTOM_VT0[0].store(dtor0 as usize, Ordering::Release);
        CUSTOM_VT0[8].store(vis0 as usize, Ordering::Release);

        let src_vt9 = (base + layout.toggle_vt9_at) as *const usize;
        for (i, slot) in CUSTOM_VT9.iter().enumerate() {
            slot.store(*src_vt9.add(i), Ordering::Release);
        }
        let dtor9: extern "system" fn(*mut u8, i32) -> *mut u8 = custom_toggle_dtor_vt9;
        let on_chg: extern "system" fn(*mut u8, usize, usize, *const u8) = custom_toggle_on_changed;
        CUSTOM_VT9[0].store(dtor9 as usize, Ordering::Release);
        CUSTOM_VT9[1].store(on_chg as usize, Ordering::Release);
    }

    let mut tab_patch = vec![0xe8];
    tab_patch.extend(to_tab);

    let mut text_patch = vec![0xe9];
    text_patch.extend(to_text);
    text_patch.extend([0x0f, 0x1f, 0x00]); // 3-byte nop -> 8 bytes == TEXT_PROLOGUE

    let mut vis_patch = vec![0xe9];
    vis_patch.extend(to_vis);
    vis_patch.extend([0x0f, 0x1f, 0x40, 0x00]); // 4-byte nop -> 9 bytes == VIS_PROLOGUE

    let mut dev_patch = vec![0xe8];
    dev_patch.extend(to_dev);

    let mut gate_patch = vec![0xe9];
    gate_patch.extend(to_gate);

    let mut fps_upd_patch = vec![0xe9];
    fps_upd_patch.extend(to_fps_upd);
    fps_upd_patch.extend([0x0f, 0x1f, 0x40, 0x00]); // 4-byte nop -> 9 bytes == FPS_UPDATE_PROLOGUE

    let mut ent_patch = vec![0xe9];
    ent_patch.extend(to_ent);
    ent_patch.extend([0x0f, 0x1f, 0x44, 0x00, 0x00]); // 5-byte nop -> 10 bytes == ENTITLEMENT_PROLOGUE

    let mut exit_patch = vec![0xe8];
    exit_patch.extend(to_exit);

    let mut fp_in_patch = vec![0xe8];
    fp_in_patch.extend(to_fp_in);

    let mut fp_cyc_patch = vec![0xe8];
    fp_cyc_patch.extend(to_fp_cyc);

    let mut fp_enf_patch = vec![0xe8];
    fp_enf_patch.extend(to_fp_enf);

    let mut fp_hood_patch = vec![0xe9];
    fp_hood_patch.extend(to_fp_hood);
    fp_hood_patch.extend([0x90, 0x90]); // 7 bytes == `cmp byte [rcx+0xdc], 1`

    let mut fp_att_patch = vec![0xe9];
    fp_att_patch.extend(to_fp_att);
    fp_att_patch.extend([0x0f, 0x1f, 0x44, 0x00, 0x00]); // 5-byte nop -> 10 bytes == FP_ATTACH_PROLOGUE

    // SAFETY: fresh executable stub memory near the image, followed by atomic
    // code writes over verified whole instructions before any title thread runs.
    unsafe {
        std::ptr::copy_nonoverlapping(tab_code.as_ptr(), tab_stub_at as *mut u8, tab_code.len());
        std::ptr::copy_nonoverlapping(text_code.as_ptr(), text_stub_at as *mut u8, text_code.len());
        std::ptr::copy_nonoverlapping(vis_code.as_ptr(), vis_stub_at as *mut u8, vis_code.len());
        std::ptr::copy_nonoverlapping(dev_code.as_ptr(), dev_stub_at as *mut u8, dev_code.len());
        std::ptr::copy_nonoverlapping(gate_code.as_ptr(), gate_stub_at as *mut u8, gate_code.len());
        std::ptr::copy_nonoverlapping(fps_upd_code.as_ptr(), fps_upd_stub_at as *mut u8, fps_upd_code.len());
        std::ptr::copy_nonoverlapping(ent_code.as_ptr(), ent_stub_at as *mut u8, ent_code.len());
        std::ptr::copy_nonoverlapping(exit_code.as_ptr(), exit_stub_at as *mut u8, exit_code.len());
        std::ptr::copy_nonoverlapping(fp_in_code.as_ptr(), fp_in_stub_at as *mut u8, fp_in_code.len());
        std::ptr::copy_nonoverlapping(fp_cyc_code.as_ptr(), fp_cyc_stub_at as *mut u8, fp_cyc_code.len());
        std::ptr::copy_nonoverlapping(fp_enf_code.as_ptr(), fp_enf_stub_at as *mut u8, fp_enf_code.len());
        std::ptr::copy_nonoverlapping(fp_hood_code.as_ptr(), fp_hood_stub_at as *mut u8, fp_hood_code.len());
        std::ptr::copy_nonoverlapping(fp_att_code.as_ptr(), fp_att_stub_at as *mut u8, fp_att_code.len());

        for (addr, patch) in [
            (text_lookup, text_patch.as_slice()),
            (vis_check, vis_patch.as_slice()),
            (dev_count_call_site, dev_patch.as_slice()),
            (fps_gate, gate_patch.as_slice()),
            (fps_update, fps_upd_patch.as_slice()),
            (entitlement, ent_patch.as_slice()),
            (exit_game_call_site, exit_patch.as_slice()),
            (fp_input_call_site, fp_in_patch.as_slice()),
            (fp_cycle_call_site, fp_cyc_patch.as_slice()),
            (fp_enforce_call_site, fp_enf_patch.as_slice()),
            (is_hood_cam, fp_hood_patch.as_slice()),
            (fp_attach_pos, fp_att_patch.as_slice()),
            (display_call_site, tab_patch.as_slice()),
        ] {
            if let Err(why) = write_code(addr, patch) {
                return Patched::Failed(why);
            }
        }
    }
    Patched::Done
}

/// Enables the native Graphics & Dev settings tabs, FPS / CPU / GPU counter
/// toggle, Ultimate Edition toggle, Enable First Person toggle, hidden
/// Mouse/First-Person/HDR settings, and Pause Menu Exit Game button unless
/// `VICTORY_GRAPHICS_MENU=0`.
///
/// Startup defaults (all live-toggleable in Settings → Dev → Developer Tools):
/// - **FPS / CPU / GPU Counter**: OFF by default (`VICTORY_FPS_COUNTER=1` to start ON).
/// - **Ultimate Edition**: ON by default (`VICTORY_ULTIMATE_EDITION=0` to start OFF).
/// - **Enable First Person**: ON by default (`VICTORY_FIRST_PERSON=0` to start OFF).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    if std::env::var("VICTORY_GRAPHICS_MENU").ok().as_deref() == Some("0") {
        return;
    }
    let (mut fps, mut ult, mut fp) = load_dev_settings();
    if let Ok(v) = std::env::var("VICTORY_FPS_COUNTER")
        && let Some(b) = parse_dev_bool(&v)
    {
        fps = b;
    }
    if let Ok(v) = std::env::var("VICTORY_ULTIMATE_EDITION")
        && let Some(b) = parse_dev_bool(&v)
    {
        ult = b;
    }
    if let Ok(v) = std::env::var("VICTORY_FIRST_PERSON")
        && let Some(b) = parse_dev_bool(&v)
    {
        fp = b;
    }
    FPS_COUNTER_ENABLED.store(fps, Ordering::Release);
    ULTIMATE_EDITION_ENABLED.store(ult, Ordering::Release);
    FIRST_PERSON_ENABLED.store(fp, Ordering::Release);
    PERSIST_DEV_SETTINGS.store(true, Ordering::Release);
    // SAFETY: as the caller says.
    let done = unsafe { apply(base, size, &TITLE) };
    let sites = format_args!(
        "{:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}, {:#x}",
        TITLE.display_setup_at + TITLE.display_call_offset,
        TITLE.text_lookup_at,
        TITLE.vis_check_at,
        TITLE.dev_count_setup_at + TITLE.dev_count_call_offset,
        TITLE.fps_gate_at,
        TITLE.fps_update_at,
        TITLE.entitlement_at,
        TITLE.exit_game_setup_at + TITLE.exit_game_call_offset,
        TITLE.fp_input_setup_at + TITLE.fp_input_call_offset,
        TITLE.fp_cycle_setup_at + TITLE.fp_cycle_call_offset,
        TITLE.fp_enforce_setup_at + TITLE.fp_enforce_call_offset,
        TITLE.is_hood_cam_at,
        TITLE.fp_attach_pos_at,
    );
    match done {
        Patched::Done => {
            tracing::info!(
                %sites,
                labels = TEXT_TABLE.len(),
                fps_counter_initial = FPS_COUNTER_ENABLED.load(Ordering::Relaxed),
                ultimate_edition_initial = ULTIMATE_EDITION_ENABLED.load(Ordering::Relaxed),
                first_person_initial = FIRST_PERSON_ENABLED.load(Ordering::Relaxed),
                "graphics_menu: native Graphics + Dev tabs (FPS counter, Ultimate Edition, First Person), hidden settings, and Pause Exit Game enabled"
            );
        }
        Patched::Differs => {
            tracing::warn!(%sites, "graphics_menu: not patched, the title's bytes there are not the ones expected (another build?)");
        }
        Patched::Failed(why) => tracing::warn!(%sites, why, "graphics_menu: not patched"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    #[test]
    fn text_table_is_strictly_sorted_and_valid() {
        assert!(!TEXT_TABLE.is_empty());
        for w in TEXT_TABLE.windows(2) {
            assert!(
                w[0].hash < w[1].hash,
                "TEXT_TABLE not strictly sorted at {:#010x} >= {:#010x}",
                w[0].hash,
                w[1].hash
            );
        }
        for it in TEXT_TABLE {
            assert_ne!(it.hash, 0, "hash 0 must never be mapped");
            // SAFETY: every entry stores a static NUL-terminated ASCII literal.
            let s = unsafe { CStr::from_ptr(it.entry.text) }.to_str().unwrap();
            assert!(!s.is_empty(), "empty text for {:#010x}", it.hash);
        }
    }

    #[test]
    fn fallback_resolves_graphics_dev_and_hidden_control_labels() {
        let lookup = |h: u32| -> Option<&'static str> {
            let ptr = text_entry_fallback(h).cast::<FakeTextEntry>();
            if ptr.is_null() {
                return None;
            }
            let mut buf = [0u8; 32];
            // SAFETY: `ptr` points to a `'static FakeTextEntry`.
            let ok = unsafe { ((*ptr).vtable.get_text)(ptr, 0, buf.as_mut_ptr()) };
            assert_eq!(ok, 1);
            // SAFETY: `get_text` wrote a static NUL-terminated C string pointer at +0x18.
            let cstr = unsafe {
                let p = buf.as_ptr().add(0x18).cast::<*const c_char>().read();
                CStr::from_ptr(p).to_str().unwrap()
            };
            Some(cstr)
        };

        assert_eq!(lookup(TITLE_GRAPHICS), Some("Graphics"));
        assert_eq!(lookup(SYNTH_TITLE_DEV), Some("Dev"));
        assert_eq!(lookup(SYNTH_SEC_DEV_TOOLS), Some("Developer Tools"));
        assert_eq!(lookup(SYNTH_TITLE_FPS_COUNTER), Some("FPS / CPU / GPU Counter"));
        assert_eq!(lookup(SYNTH_TITLE_ULTIMATE_EDITION), Some("Ultimate Edition"));
        assert_eq!(lookup(SYNTH_TITLE_FIRST_PERSON), Some("Enable First Person"));
        assert_eq!(lookup(0xd95a_c7f9), Some("First Person On-Foot Field of View"));
        assert_eq!(lookup(0x01f0_6877), Some("First Person Vehicle Field of View"));
        assert_eq!(lookup(0x1968_611c), Some("First Person Control Scheme"));
        assert_eq!(lookup(SYNTH_TITLE_MOTION_BLUR), Some("Motion Blur"));
        assert_eq!(lookup(0xdead_beef), None);
    }

    #[test]
    fn title_layout_calls_and_prologues_are_consistent() {
        assert!(check_rel_call(
            TITLE.display_setup_at,
            TITLE.display_setup_bytes,
            TITLE.display_call_offset,
            TITLE.register_tab_at
        ));
        assert!(check_rel_call(
            TITLE.dev_count_setup_at,
            TITLE.dev_count_setup_bytes,
            TITLE.dev_count_call_offset,
            TITLE.count_sections_at
        ));
        assert!(check_rel_call(
            TITLE.exit_game_setup_at,
            TITLE.exit_game_setup_bytes,
            TITLE.exit_game_call_offset,
            TITLE.set_exit_game_visible_at
        ));
        assert!(check_rel_call(
            TITLE.fp_input_setup_at,
            TITLE.fp_input_setup_bytes,
            TITLE.fp_input_call_offset,
            TITLE.has_input_action_at
        ));
        assert!(check_rel_call(
            TITLE.fp_cycle_setup_at,
            TITLE.fp_cycle_setup_bytes,
            TITLE.fp_cycle_call_offset,
            TITLE.cycle_view_mode_at
        ));
        assert!(check_rel_call(
            TITLE.fp_enforce_setup_at,
            TITLE.fp_enforce_setup_bytes,
            TITLE.fp_enforce_call_offset,
            TITLE.enforce_fp_at
        ));
        assert!(TITLE.text_lookup_head.starts_with(&TEXT_PROLOGUE));
        assert!(TITLE.vis_check_head.starts_with(&VIS_PROLOGUE));
        assert!(TITLE.fps_update_head.starts_with(&FPS_UPDATE_PROLOGUE));
        assert!(TITLE.entitlement_head.starts_with(&ENTITLEMENT_PROLOGUE));
        assert!(TITLE.fp_attach_pos_head.starts_with(&FP_ATTACH_PROLOGUE));
        assert!(TITLE.is_hood_cam_head.len() >= 7);
    }

    #[test]
    fn dev_settings_format_and_parse_round_trip() {
        let text = format_dev_settings(true, false, true);
        assert_eq!(parse_dev_settings(&text), (Some(true), Some(false), Some(true)));
        let partial = "# comment\nfps_counter=0\nfirst_person=false\n";
        assert_eq!(parse_dev_settings(partial), (Some(false), None, Some(false)));
    }

    #[cfg(windows)]
    #[test]
    fn patched_synthetic_image_exercises_all_seven_hooks() {
        use std::sync::Mutex;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };

        static REGISTERED: Mutex<Vec<(usize, u32, u32, u32, u32)>> = Mutex::new(Vec::new());
        static EXIT_GAME_VISIBLE_SEEN: Mutex<Vec<u8>> = Mutex::new(Vec::new());
        static FPS_ATTACH_LOG: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
        static DEV_SECTION_BUF: Mutex<Option<Box<[usize; 8]>>> = Mutex::new(None);
        static mut FAKE_SECTION: [u64; 3] = [0; 3]; // [cap|len, ptr, pad]

        extern "system" fn fake_register_tab(this: usize, cat_id: *const u32, name: u32, title: u32, layout: u32) {
            // SAFETY: caller passes valid pointer to stack u32.
            let id = unsafe { *cat_id };
            REGISTERED.lock().unwrap().push((this, id, name, title, layout));
        }

        extern "system" fn fake_set_exit_game(_this: usize, visible: u8) {
            EXIT_GAME_VISIBLE_SEEN.lock().unwrap().push(visible);
        }

        extern "system" fn fake_get_ui_mgr() -> *mut u8 {
            0x2222_0000 as *mut u8
        }

        extern "system" fn fake_get_movie_view(inner: *mut u8) -> *mut u8 {
            inner
        }

        extern "system" fn fake_attach(_mgr: *mut u8, _layer: *const u32, _mv: *mut u8) {
            FPS_ATTACH_LOG.lock().unwrap().push("attach");
        }

        extern "system" fn fake_detach(_mgr: *mut u8, _layer: *const u32, _mv: *mut u8) {
            FPS_ATTACH_LOG.lock().unwrap().push("detach");
        }

        extern "system" fn fake_toggle_base_ctor(
            widget: *mut u8,
            wid: *const u32,
            title: u32,
            desc: u32,
            _p5: u32,
            _p6: u8,
            _p7: u8,
            _p8: u8,
            _p9: u8,
            _p10: u32,
        ) {
            // SAFETY: `widget` is a fresh `CustomToggleWidget` buffer.
            unsafe {
                widget.add(0x34).cast::<u32>().write(*wid);
                widget.add(0x1c).cast::<u32>().write(title);
                widget.add(0x20).cast::<u32>().write(desc);
            }
        }

        extern "system" fn fake_noop(_this: *mut u8) {}

        extern "system" fn fake_get_section(_this: *mut u8, _info: *const [u32; 2]) -> *mut u8 {
            let mut arr = Box::new([0usize; 8]);
            let data_ptr = arr.as_mut_ptr().cast::<*mut u8>();
            *DEV_SECTION_BUF.lock().unwrap() = Some(arr);
            // SAFETY: single-threaded test owns `FAKE_SECTION`.
            unsafe {
                let sec = std::ptr::addr_of_mut!(FAKE_SECTION).cast::<u8>();
                sec.cast::<u32>().write(8); // cap
                sec.add(4).cast::<u32>().write(0); // len
                sec.add(8).cast::<*mut *mut u8>().write(data_ptr);
                sec
            }
        }

        extern "system" fn fake_grow_vec(_sec: *mut u8, _new_cap: u32) {}

        extern "system" fn fake_count_sections(_this: *mut u8, out_count: *mut i32) -> i32 {
            // SAFETY: single-threaded test owns `FAKE_SECTION`.
            unsafe {
                let n = std::ptr::addr_of!(FAKE_SECTION).cast::<u32>().add(1).read() as i32;
                *out_count = n;
                n + 2
            }
        }

        extern "system" fn fake_has_input_action(count: u32, arr: *const *const u8, hash: u32) -> u8 {
            // SAFETY: test passes valid array of `count` pointers to 0x28-byte action records.
            unsafe {
                for i in 0..count as usize {
                    let rec = *arr.add(i);
                    if !rec.is_null() && rec.add(0x24).cast::<u32>().read() == hash {
                        return 1;
                    }
                }
            }
            0
        }

        extern "system" fn fake_set_view_mode(mgr: *mut u8, mode: i32) {
            // SAFETY: test passes a valid 0x100-byte fake `camViewModeManager`.
            unsafe {
                let cur = mgr.add(0x98).cast::<i32>().read();
                if cur != mode {
                    mgr.add(0x9c).cast::<i32>().write(cur);
                    mgr.add(0x98).cast::<i32>().write(mode);
                }
            }
        }

        static FAKE_IN_VEHICLE: AtomicBool = AtomicBool::new(false);

        extern "system" fn fake_cycle_view_mode(mgr: *mut u8) {
            // SAFETY: test passes a valid 0x100-byte fake `camViewModeManager`:
            // on-foot cycles 0 -> 1 -> 2 -> 0; in-vehicle cycles 0 -> 1 -> 2 -> (ac=3, d9=1 Hood) -> 0.
            unsafe {
                let cur = mgr.add(0xac).cast::<i32>().read();
                let was_hood = mgr.add(0xd9).read() != 0;
                mgr.add(0xd9).write(0);
                if was_hood {
                    mgr.add(0xac).cast::<i32>().write(0);
                } else if cur >= 2 {
                    if FAKE_IN_VEHICLE.load(Ordering::Acquire) {
                        mgr.add(0xac).cast::<i32>().write(3);
                        mgr.add(0xd9).write(1);
                    } else {
                        mgr.add(0xac).cast::<i32>().write(0);
                    }
                } else {
                    mgr.add(0xac).cast::<i32>().write(cur + 1);
                }
            }
        }

        extern "system" fn fake_enforce_fp(mgr: *mut u8) {
            // SAFETY: mirrors `FUN_144224620`: if `*(mgr+0x30) != 0 && **(byte**)(mgr+0x38) != 0`, kick mode 2 -> 0.
            unsafe {
                let expr = mgr.add(0x30).cast::<usize>().read();
                let ptr = mgr.add(0x38).cast::<*const u8>().read();
                let blocked = (expr != 0 && !ptr.is_null() && *ptr != 0)
                    || mgr.add(0xd3).read() != 0
                    || mgr.add(0xde).read() != 0;
                if blocked && mgr.add(0x98).cast::<i32>().read() == 2 {
                    fake_set_view_mode(mgr, 0);
                }
                mgr.add(0xd3).write(0);
            }
        }

        extern "system" fn fake_head_pos(
            behavior: *mut u8,
            out_pos: *mut [f32; 4],
            _ped: *const u8,
            _veh: *const u8,
            _offset: *mut [f32; 4],
        ) {
            // SAFETY: `behavior + 0x48` holds the metadata pointer with bone tag at `+0x20`.
            unsafe {
                let meta = behavior.add(0x48).cast::<*const u8>().read();
                let bone = meta.add(0x20).cast::<u32>().read();
                out_pos.write([bone as f32, 0.2, 0.72, 0.0]);
            }
        }

        extern "system" fn fake_pitch_offset(_behavior: *mut u8, offset: *mut [f32; 4]) {
            // SAFETY: test passes a valid writable `[f32; 4]` offset buffer.
            unsafe {
                let mut cur = offset.read();
                cur[2] += 0.25;
                offset.write(cur);
            }
        }

        // Helper to emit `mov rax, target ; jmp rax` at `dst`.
        unsafe fn emit_thunk(dst: *mut u8, target: usize) {
            let mut b = vec![0x48, 0xb8];
            b.extend((target as u64).to_le_bytes());
            b.extend([0xff, 0xe0]);
            // SAFETY: caller ensures `dst` has >= 12 writable bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), dst, b.len());
            }
        }

        // SAFETY: fresh RWX allocation owned by this test.
        unsafe {
            let image = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!image.is_null());

            // 0x100: Display caller -> calls 0x200 (fake_register_tab)
            let mut caller = vec![0x56, 0x48, 0x83, 0xec, 0x38, 0x48, 0x89, 0xce];
            let setup_start = caller.len();
            caller.extend([
                0x48, 0x8d, 0x54, 0x24, 0x28, 0x48, 0x89, 0xf1, 0x41, 0xb8, 0x47, 0x2a, 0xd8, 0x17, 0x41, 0xb9, 0x17, 0xa7, 0x99,
                0xc3, 0xc7, 0x44, 0x24, 0x20, 0xd5, 0x46, 0xdf, 0xe4, 0xc7, 0x02, 0xf1, 0x18, 0xb1, 0x8c,
            ]);
            let call_off = caller.len() - setup_start;
            caller.push(0xe8);
            caller.extend(((0x200i32) - ((0x100 + caller.len() + 4) as i32)).to_le_bytes());
            let setup_bytes: &'static [u8] = Box::leak(caller[setup_start..].to_vec().into_boxed_slice());
            caller.extend([0x48, 0x83, 0xc4, 0x38, 0x5e, 0xc3]);
            std::ptr::copy_nonoverlapping(caller.as_ptr(), image.add(0x100), caller.len());
            emit_thunk(image.add(0x200), fake_register_tab as *const () as usize);

            // 0x300: fake text lookup
            let mut text_fn = TEXT_PROLOGUE.to_vec();
            text_fn.extend([0x31, 0xc0, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc3]);
            let text_head: &'static [u8] = Box::leak(text_fn[..10].to_vec().into_boxed_slice());
            std::ptr::copy_nonoverlapping(text_fn.as_ptr(), image.add(0x300), text_fn.len());

            // 0x400: fake vis check (marks hidden=2, returns 0 so we prove our unlock returns 1!)
            let mut vis_fn = VIS_PROLOGUE.to_vec();
            vis_fn.extend([0xc6, 0x41, 0x38, 0x02, 0x31, 0xc0, 0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3]);
            let vis_head: &'static [u8] = Box::leak(vis_fn[..12].to_vec().into_boxed_slice());
            std::ptr::copy_nonoverlapping(vis_fn.as_ptr(), image.add(0x400), vis_fn.len());

            // 0x500: Dev tab count caller -> calls 0x600 (fake_count_sections)
            let mut dev_caller = vec![0x48, 0x83, 0xec, 0x28];
            let dev_start = dev_caller.len();
            dev_caller.push(0xe8);
            dev_caller.extend(((0x600i32) - ((0x500 + dev_caller.len() + 4) as i32)).to_le_bytes());
            let dev_bytes: &'static [u8] = Box::leak(dev_caller[dev_start..].to_vec().into_boxed_slice());
            dev_caller.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
            std::ptr::copy_nonoverlapping(dev_caller.as_ptr(), image.add(0x500), dev_caller.len());
            emit_thunk(image.add(0x600), fake_count_sections as *const () as usize);

            // 0x700: FPS gate (returns 0 originally)
            let fps_gate_bytes: &'static [u8] = &[0x31, 0xc0, 0x90, 0x90, 0x90, 0xc3];
            std::ptr::copy_nonoverlapping(fps_gate_bytes.as_ptr(), image.add(0x700), fps_gate_bytes.len());

            // 0x800: FPS update (increments byte at [rcx+0x10] when original runs)
            let mut fps_upd = FPS_UPDATE_PROLOGUE.to_vec();
            fps_upd.extend([0xfe, 0x41, 0x10, 0x48, 0x83, 0xc4, 0x68, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3]);
            let fps_upd_head: &'static [u8] = Box::leak(fps_upd[..12].to_vec().into_boxed_slice());
            std::ptr::copy_nonoverlapping(fps_upd.as_ptr(), image.add(0x800), fps_upd.len());

            // 0x900: entitlement check (returns 0 originally)
            let mut ent_fn = ENTITLEMENT_PROLOGUE.to_vec();
            ent_fn.extend([0x31, 0xc0, 0x48, 0x83, 0xc4, 0x28, 0xc3]);
            let ent_head: &'static [u8] = Box::leak(ent_fn[..12].to_vec().into_boxed_slice());
            std::ptr::copy_nonoverlapping(ent_fn.as_ptr(), image.add(0x900), ent_fn.len());

            // 0xa00: ExitGameVisible caller (passes dl=0 to 0xb00)
            let mut exit_caller = vec![0x48, 0x83, 0xec, 0x28, 0x31, 0xd2];
            let exit_start = exit_caller.len();
            exit_caller.push(0xe8);
            exit_caller.extend(((0xb00i32) - ((0xa00 + exit_caller.len() + 4) as i32)).to_le_bytes());
            let exit_bytes: &'static [u8] = Box::leak(exit_caller[exit_start..].to_vec().into_boxed_slice());
            exit_caller.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
            std::ptr::copy_nonoverlapping(exit_caller.as_ptr(), image.add(0xa00), exit_caller.len());
            emit_thunk(image.add(0xb00), fake_set_exit_game as *const () as usize);

            // 0xc00: fp_input caller -> calls 0x10e0 (fake_has_input_action)
            let mut fp_in_caller = vec![0x48, 0x83, 0xec, 0x28];
            let fp_in_start = fp_in_caller.len();
            fp_in_caller.push(0xe8);
            fp_in_caller.extend(((0x10e0i32) - ((0xc00 + fp_in_caller.len() + 4) as i32)).to_le_bytes());
            let fp_in_bytes: &'static [u8] = Box::leak(fp_in_caller[fp_in_start..].to_vec().into_boxed_slice());
            fp_in_caller.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
            std::ptr::copy_nonoverlapping(fp_in_caller.as_ptr(), image.add(0xc00), fp_in_caller.len());

            // 0xc40: fp_cycle caller -> calls 0x1100 (fake_cycle_view_mode)
            let mut fp_cyc_caller = vec![0x48, 0x83, 0xec, 0x28];
            let fp_cyc_start = fp_cyc_caller.len();
            fp_cyc_caller.push(0xe8);
            fp_cyc_caller.extend(((0x1100i32) - ((0xc40 + fp_cyc_caller.len() + 4) as i32)).to_le_bytes());
            let fp_cyc_bytes: &'static [u8] = Box::leak(fp_cyc_caller[fp_cyc_start..].to_vec().into_boxed_slice());
            fp_cyc_caller.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
            std::ptr::copy_nonoverlapping(fp_cyc_caller.as_ptr(), image.add(0xc40), fp_cyc_caller.len());

            // 0xc80: fp_enforce caller -> calls 0x1120 (fake_enforce_fp)
            let mut fp_enf_caller = vec![0x48, 0x83, 0xec, 0x28];
            let fp_enf_start = fp_enf_caller.len();
            fp_enf_caller.push(0xe8);
            fp_enf_caller.extend(((0x1120i32) - ((0xc80 + fp_enf_caller.len() + 4) as i32)).to_le_bytes());
            let fp_enf_bytes: &'static [u8] = Box::leak(fp_enf_caller[fp_enf_start..].to_vec().into_boxed_slice());
            fp_enf_caller.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
            std::ptr::copy_nonoverlapping(fp_enf_caller.as_ptr(), image.add(0xc80), fp_enf_caller.len());

            // 0xd00: fake IsHoodCam leaf (overwritten by jmp -> fp_is_hood_cam)
            let is_hood_bytes: &'static [u8] = &[0xb0, 0x01, 0x90, 0x90, 0x90, 0x90, 0x90, 0xc3];
            std::ptr::copy_nonoverlapping(is_hood_bytes.as_ptr(), image.add(0xd00), is_hood_bytes.len());

            // 0xd40: fake FUN_14427e590 (FP_ATTACH_PROLOGUE ; writes sentinel 99.0f into [rdx] ; epilogue)
            let mut fp_att_fn = FP_ATTACH_PROLOGUE.to_vec();
            // mov dword [rdx], 0x42c60000 (99.0f) ; add rsp, 28h ; pop rdi ; pop rsi ; ret
            fp_att_fn.extend([0xc7, 0x02, 0x00, 0x00, 0xc6, 0x42, 0x48, 0x83, 0xc4, 0x28, 0x5f, 0x5e, 0xc3]);
            let fp_att_head: &'static [u8] = Box::leak(fp_att_fn[..12].to_vec().into_boxed_slice());
            std::ptr::copy_nonoverlapping(fp_att_fn.as_ptr(), image.add(0xd40), fp_att_fn.len());

            // Helper thunks & data slots at 0x1000..0x1480
            emit_thunk(image.add(0x1000), fake_get_section as *const () as usize);
            emit_thunk(image.add(0x1020), fake_grow_vec as *const () as usize);
            emit_thunk(image.add(0x1040), fake_toggle_base_ctor as *const () as usize);
            emit_thunk(image.add(0x1060), fake_get_ui_mgr as *const () as usize);
            emit_thunk(image.add(0x1080), fake_get_movie_view as *const () as usize);
            emit_thunk(image.add(0x10a0), fake_attach as *const () as usize);
            emit_thunk(image.add(0x10c0), fake_detach as *const () as usize);
            emit_thunk(image.add(0x10e0), fake_has_input_action as *const () as usize);
            emit_thunk(image.add(0x1100), fake_cycle_view_mode as *const () as usize);
            emit_thunk(image.add(0x1120), fake_enforce_fp as *const () as usize);
            emit_thunk(image.add(0x1140), fake_set_view_mode as *const () as usize);
            emit_thunk(image.add(0x1160), fake_head_pos as *const () as usize);
            emit_thunk(image.add(0x1180), fake_pitch_offset as *const () as usize);

            // Fake vt0 (0x1200) and vt9 (0x1300) filled with `fake_noop`.
            for i in 0..VT0_SLOTS {
                image.add(0x1200 + i * 8).cast::<usize>().write(fake_noop as *const () as usize);
            }
            for i in 0..VT9_SLOTS {
                image.add(0x1300 + i * 8).cast::<usize>().write(fake_noop as *const () as usize);
            }
            // cond_attr_id at 0x1400, fps_loaded_flag at 0x1404, fps_layer_id at 0x1408
            image.add(0x1400).cast::<u32>().write(0xabcd_1234);
            image.add(0x1404).write(1); // pretend fps_counter already loaded once
            image.add(0x1408).cast::<u32>().write(0x5555_6666);

            let layout = Layout {
                display_setup_at: 0x100 + setup_start,
                display_setup_bytes: setup_bytes,
                display_call_offset: call_off,
                register_tab_at: 0x200,
                text_lookup_at: 0x300,
                text_lookup_head: text_head,
                vis_check_at: 0x400,
                vis_check_head: vis_head,
                cond_attr_id_at: 0x1400,
                dev_count_setup_at: 0x500 + dev_start,
                dev_count_setup_bytes: dev_bytes,
                dev_count_call_offset: 0,
                count_sections_at: 0x600,
                get_section_at: 0x1000,
                grow_vec_at: 0x1020,
                toggle_base_ctor_at: 0x1040,
                toggle_vt0_at: 0x1200,
                toggle_vt1_at: 0x1200,
                toggle_vt2_at: 0x1200,
                toggle_vt9_at: 0x1300,
                fps_gate_at: 0x700,
                fps_gate_head: fps_gate_bytes,
                fps_update_at: 0x800,
                fps_update_head: fps_upd_head,
                fps_loaded_flag_at: 0x1404,
                fps_layer_id_at: 0x1408,
                fps_frame_ticks_at: 0x1410,
                fps_wait_ticks_at: 0x1440,
                fps_wait_start_at: 0x1470,
                fps_wait_end_at: 0x1478,
                get_ui_mgr_at: 0x1060,
                get_movie_view_at: 0x1080,
                attach_movie_view_at: 0x10a0,
                detach_movie_view_at: 0x10c0,
                entitlement_at: 0x900,
                entitlement_head: ent_head,
                exit_game_setup_at: 0xa00 + exit_start,
                exit_game_setup_bytes: exit_bytes,
                exit_game_call_offset: 0,
                set_exit_game_visible_at: 0xb00,
                fp_input_setup_at: 0xc00 + fp_in_start,
                fp_input_setup_bytes: fp_in_bytes,
                fp_input_call_offset: 0,
                has_input_action_at: 0x10e0,
                fp_cycle_setup_at: 0xc40 + fp_cyc_start,
                fp_cycle_setup_bytes: fp_cyc_bytes,
                fp_cycle_call_offset: 0,
                cycle_view_mode_at: 0x1100,
                fp_enforce_setup_at: 0xc80 + fp_enf_start,
                fp_enforce_setup_bytes: fp_enf_bytes,
                fp_enforce_call_offset: 0,
                enforce_fp_at: 0x1120,
                set_view_mode_at: 0x1140,
                gameplay_director_ptr_at: 0,
                follow_vehicle_ptr_at: 0,
                is_hood_cam_at: 0xd00,
                is_hood_cam_head: is_hood_bytes,
                fp_attach_pos_at: 0xd40,
                fp_attach_pos_head: fp_att_head,
                fp_head_pos_at: 0x1160,
                fp_pitch_offset_at: 0x1180,
            };

            // Verify startup defaults: FPS Counter OFF, Ultimate Edition ON, First Person ON.
            assert!(!FPS_COUNTER_ENABLED.load(Ordering::Acquire));
            assert!(ULTIMATE_EDITION_ENABLED.load(Ordering::Acquire));
            assert!(FIRST_PERSON_ENABLED.load(Ordering::Acquire));

            FPS_COUNTER_ENABLED.store(false, Ordering::Release);
            ULTIMATE_EDITION_ENABLED.store(false, Ordering::Release);
            FIRST_PERSON_ENABLED.store(false, Ordering::Release);
            assert_eq!(apply(image as usize, 0x10000, &layout), Patched::Done);
            assert_eq!(apply(image as usize, 0x10000, &layout), Patched::Differs);

            // 1. Tab hook registers Display, Graphics, and Dev.
            REGISTERED.lock().unwrap().clear();
            let run_tabs: extern "system" fn(usize) = std::mem::transmute(image.add(0x100));
            run_tabs(0x5555_0000);
            assert_eq!(
                REGISTERED.lock().unwrap().clone(),
                vec![
                    (0x5555_0000, 0x8cb1_18f1, 0x17d8_2a47, 0xc399_a717, LAYOUT_DEFAULT),
                    (0x5555_0000, CAT_GRAPHICS, NAME_GRAPHICS, TITLE_GRAPHICS, LAYOUT_DEFAULT),
                    (0x5555_0000, CAT_DEV, NAME_DEV, SYNTH_TITLE_DEV, LAYOUT_DEFAULT),
                ]
            );

            // 2. Dev tab populates FPS Counter + Ultimate Edition + Enable First Person toggles!
            let mut fake_settings_this = vec![0u8; 0x300];
            fake_settings_this.as_mut_ptr().add(0x22c).cast::<u32>().write(CAT_DEV);
            let mut item_count = 0i32;
            let run_dev: extern "system" fn(*mut u8, *mut i32) -> i32 = std::mem::transmute(image.add(0x500));
            assert_eq!(run_dev(fake_settings_this.as_mut_ptr(), &mut item_count), 5);
            assert_eq!(item_count, 3);

            let sec_data = std::ptr::addr_of!(FAKE_SECTION).cast::<u8>().add(8).cast::<*mut *mut u8>().read();
            let w_fps = *sec_data.add(0);
            let w_ult = *sec_data.add(1);
            let w_fp = *sec_data.add(2);
            assert_eq!(w_fps.add(0x34).cast::<u32>().read(), TYPE_TOGGLE);
            assert_eq!(w_ult.add(0x34).cast::<u32>().read(), TYPE_TOGGLE);
            assert_eq!(w_fp.add(0x34).cast::<u32>().read(), TYPE_TOGGLE);
            assert_eq!(w_fps.add(0x1c).cast::<u32>().read(), SYNTH_TITLE_FPS_COUNTER);
            assert_eq!(w_ult.add(0x1c).cast::<u32>().read(), SYNTH_TITLE_ULTIMATE_EDITION);
            assert_eq!(w_fp.add(0x1c).cast::<u32>().read(), SYNTH_TITLE_FIRST_PERSON);

            // Toggle FPS Counter ON via vt9[1] (on_changed), then verify gate + attach + update + detach!
            let fps_gate_fn: extern "system" fn() -> u8 = std::mem::transmute(image.add(0x700));
            let fps_upd_fn: extern "system" fn(*mut u8) = std::mem::transmute(image.add(0x800));
            let mut fake_mv_inner = [0u8; 16];
            let mut fake_mv_handle = [0usize; 2];
            fake_mv_handle[1] = fake_mv_inner.as_mut_ptr() as usize;
            let mut fake_fps_mgr = [0u8; 0x20];
            fake_fps_mgr.as_mut_ptr().add(8).cast::<usize>().write(fake_mv_handle.as_mut_ptr() as usize);

            FPS_ATTACH_LOG.lock().unwrap().clear();
            assert_eq!(fps_gate_fn(), 0);
            fps_upd_fn(fake_fps_mgr.as_mut_ptr());
            assert_eq!(fake_fps_mgr[0x10], 0); // skipped when off

            w_fps.add(0x54).write(1);
            let on_chg_fps: extern "system" fn(*mut u8, usize, usize, *const u8) =
                std::mem::transmute(CUSTOM_VT9[1].load(Ordering::Acquire));
            on_chg_fps(w_fps.add(0x48), 0, 0, w_fps.add(0x54));
            assert_eq!(fps_gate_fn(), 1);
            fps_upd_fn(fake_fps_mgr.as_mut_ptr());
            assert_eq!(fake_fps_mgr[0x10], 1); // original ran!
            assert_eq!(FPS_ATTACH_LOG.lock().unwrap().clone(), vec!["attach"]);
            std::thread::sleep(std::time::Duration::from_millis(2));
            fps_upd_fn(fake_fps_mgr.as_mut_ptr());
            assert_eq!(fake_fps_mgr[0x10], 2);
            assert!(image.add(0x1410).cast::<u64>().read() > 0, "live QPC frame ticks populated");

            // Toggle FPS Counter OFF -> detaches cleanly on next frame!
            w_fps.add(0x54).write(0);
            on_chg_fps(w_fps.add(0x48), 0, 0, w_fps.add(0x54));
            assert_eq!(fps_gate_fn(), 0);
            fps_upd_fn(fake_fps_mgr.as_mut_ptr());
            assert_eq!(fake_fps_mgr[0x10], 2); // skipped!
            assert_eq!(FPS_ATTACH_LOG.lock().unwrap().clone(), vec!["attach", "detach"]);

            // Toggle Ultimate Edition ON -> entitlement check returns 1 for 0x2040a77, preserves 0x0b119f6d!
            let ent_check: extern "system" fn(u32) -> u8 = std::mem::transmute(image.add(0x900));
            assert_eq!(ent_check(0x0204_0a77), 0);
            w_ult.add(0x54).write(1);
            on_chg_fps(w_ult.add(0x48), 0, 0, w_ult.add(0x54));
            assert_eq!(ent_check(0x0204_0a77), 1);
            assert_eq!(ent_check(0x820f_c174), 1);
            assert_eq!(ent_check(0x0b11_9f6d), 0);

            // Toggle Enable First Person ON -> View button cycles Close(0)->Med(1)->Far(2)->FP(mode=2)->Close(0),
            // bypasses global metadata disable flag at *(mgr+0x38), and exits FP immediately when toggled OFF!
            let fp_in_fn: extern "system" fn(u32, *const *const u8, u32) -> u8 = std::mem::transmute(image.add(0xc00));
            let fp_cyc_fn: extern "system" fn(*mut u8) = std::mem::transmute(image.add(0xc40));
            let fp_enf_fn: extern "system" fn(*mut u8) = std::mem::transmute(image.add(0xc80));

            let meta_block_flag: u8 = 1; // simulate global DisableFirstPerson metadata flag = 1!
            let mut fake_vm = [0u8; 0x100];
            fake_vm.as_mut_ptr().add(0x30).cast::<usize>().write(0xdead_beef);
            fake_vm.as_mut_ptr().add(0x38).cast::<*const u8>().write(&meta_block_flag);
            fake_vm.as_mut_ptr().add(0xd8).write(1);

            // While toggle is OFF (on-foot): cycling wraps 0 -> 1 -> 2 -> 0 without entering FP.
            FAKE_IN_VEHICLE.store(false, Ordering::Release);
            fp_enf_fn(fake_vm.as_mut_ptr());
            for expected_ac in [1i32, 2, 0] {
                fp_cyc_fn(fake_vm.as_mut_ptr());
                assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 0);
                assert_eq!(fake_vm.as_ptr().add(0xac).cast::<i32>().read(), expected_ac);
                assert_eq!(fake_vm[0xd9], 0);
            }

            // While toggle is OFF (in-vehicle): vanilla Hood cam (ac=3, d9=1) is preserved!
            FAKE_IN_VEHICLE.store(true, Ordering::Release);
            for (expected_ac, expected_d9) in [(1i32, 0u8), (2, 0), (3, 1), (0, 0)] {
                fp_cyc_fn(fake_vm.as_mut_ptr());
                assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 0);
                assert_eq!(fake_vm.as_ptr().add(0xac).cast::<i32>().read(), expected_ac);
                assert_eq!(fake_vm[0xd9], expected_d9);
            }

            // Flip Enable First Person ON via Dev widget callback.
            w_fp.add(0x54).write(1);
            on_chg_fps(w_fp.add(0x48), 0, 0, w_fp.add(0x54));

            // In-vehicle with Enable First Person ON: cycles 0 -> 1 -> 2 -> normal FP (mode=2, ac=0, d9=0),
            // skipping Third-Person Hood cam completely!
            fp_cyc_fn(fake_vm.as_mut_ptr());
            assert_eq!(fake_vm.as_ptr().add(0xac).cast::<i32>().read(), 1);
            assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 0);
            assert_eq!(fake_vm[0xd9], 0);
            fp_cyc_fn(fake_vm.as_mut_ptr());
            assert_eq!(fake_vm.as_ptr().add(0xac).cast::<i32>().read(), 2);
            assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 0);
            assert_eq!(fake_vm[0xd9], 0);
            fp_cyc_fn(fake_vm.as_mut_ptr());
            assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 2);
            assert_eq!(fake_vm.as_ptr().add(0xac).cast::<i32>().read(), 0);
            assert_eq!(fake_vm[0xd9], 0);

            // Enforcement hook must keep mode=2 even though meta_block_flag == 1, restore +0x30,
            // AND clear any stale vehicle Hood flag (+0xd9 / +0xac > 2) set underneath First Person!
            fake_vm.as_mut_ptr().add(0xac).cast::<i32>().write(3);
            fake_vm.as_mut_ptr().add(0xd9).write(1);
            fp_enf_fn(fake_vm.as_mut_ptr());
            assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 2);
            assert_eq!(fake_vm.as_ptr().add(0x30).cast::<usize>().read(), 0xdead_beef);
            assert_eq!(fake_vm[0xd9], 0);
            assert_eq!(fake_vm.as_ptr().add(0xac).cast::<i32>().read(), 0);

            // Hook 8d (IsHoodCam): suppressed to 0 while in First Person (mode=2) even if dc/db/e6/d9 are set,
            // while preserving normal behavior in Third Person (mode=0).
            let is_hood_fn: extern "system" fn(*const u8) -> u8 = std::mem::transmute(image.add(0xd00));
            fake_vm[0xdc] = 1;
            fake_vm[0xdb] = 1;
            fake_vm[0xe6] = 1;
            assert_eq!(is_hood_fn(fake_vm.as_ptr()), 0);
            fake_vm.as_mut_ptr().add(0x98).cast::<i32>().write(0);
            assert_eq!(is_hood_fn(fake_vm.as_ptr()), 1);
            fake_vm.as_mut_ptr().add(0x98).cast::<i32>().write(2);
            fake_vm[0xdc] = 0;
            fake_vm[0xdb] = 0;
            fake_vm[0xe6] = 0;

            // Hook 8e (FUN_14427e590): captures mode=0 head-bone metadata and redirects vehicle
            // attach modes (1/2/3) to FUN_14427e850 (driver head bone in vehicle-local space) +
            // head-to-eye offset + pitch curve when FIRST_PERSON_ENABLED is on!
            let fp_att_call: extern "system" fn(*mut u8, *mut [f32; 4], *const u8, *const u8, *mut [f32; 4]) =
                std::mem::transmute(image.add(0xd40));
            let mut head_meta = [0u8; 0xc0];
            head_meta.as_mut_ptr().add(0x1c).cast::<u32>().write(0); // mode=0 (ped head)
            head_meta.as_mut_ptr().add(0x20).cast::<u32>().write(0x1234); // captured head bone tag
            head_meta.as_mut_ptr().add(0x40).cast::<[f32; 4]>().write([0.0, 0.08, 0.05, 0.0]);

            let mut veh_meta = [0u8; 0xc0];
            let mut fake_beh = [0u8; 0x60];
            let fake_ped = [1u8; 16];
            let fake_veh = [2u8; 16];
            let mut out_pos = [0.0f32; 4];
            let mut offset = [0.0f32; 4];

            // mode=0 (ped head) -> runs original trampoline (99.0f sentinel) and caches `head_meta`.
            fake_beh.as_mut_ptr().add(0x48).cast::<*const u8>().write(head_meta.as_ptr());
            fp_att_call(fake_beh.as_mut_ptr(), &mut out_pos, fake_ped.as_ptr(), fake_ped.as_ptr(), &mut offset);
            assert_eq!(out_pos[0], 99.0);
            assert_eq!(FP_HEAD_META_PTR.load(Ordering::Acquire), head_meta.as_ptr() as usize);

            // mode=2 (vehicle seat bone) & mode=3 (Hood) -> redirected to fake_head_pos with cached head_meta!
            fake_beh.as_mut_ptr().add(0x48).cast::<*const u8>().write(veh_meta.as_ptr());
            for m in [1u32, 2, 3] {
                veh_meta.as_mut_ptr().add(0x1c).cast::<u32>().write(m);
                out_pos = [0.0; 4];
                offset = [0.0; 4];
                fp_att_call(fake_beh.as_mut_ptr(), &mut out_pos, fake_ped.as_ptr(), fake_veh.as_ptr(), &mut offset);
                assert_eq!(out_pos, [0x1234u32 as f32, 0.2, 0.72, 0.0]);
                assert_eq!(offset, [0.0, 0.08, 0.30, 0.0]); // 0.05 head eye offset + 0.25 pitch curve
            }

            // On-foot cycle also works identically (0 -> 1 -> 2 -> FP -> 0).
            FAKE_IN_VEHICLE.store(false, Ordering::Release);

            // Pressing View (ACTION_VIEW_CYCLE_NEXT) while in FP returns 1 from fp_input and resets to Close(0) on fp_cycle!
            let mut action_rec = [0u8; 0x28];
            action_rec.as_mut_ptr().add(0x24).cast::<u32>().write(ACTION_VIEW_CYCLE_NEXT);
            let action_ptrs = [action_rec.as_ptr()];
            assert_eq!(fp_in_fn(1, action_ptrs.as_ptr(), 0x5596_a781), 1);
            fake_set_view_mode(fake_vm.as_mut_ptr(), 0); // game's 0x1442244b1 branch
            fake_vm.as_mut_ptr().add(0xac).cast::<i32>().write(2); // pretend saved dist was Far
            fp_cyc_fn(fake_vm.as_mut_ptr()); // must land cleanly on Close(0), not advance!
            assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 0);
            assert_eq!(fake_vm.as_ptr().add(0xac).cast::<i32>().read(), 0);

            // Re-enter FP, then flip Dev toggle OFF -> fp_enforce immediately exits back to Third Person!
            fake_set_view_mode(fake_vm.as_mut_ptr(), 2);
            w_fp.add(0x54).write(0);
            on_chg_fps(w_fp.add(0x48), 0, 0, w_fp.add(0x54));
            fp_enf_fn(fake_vm.as_mut_ptr());
            assert_eq!(fake_vm.as_ptr().add(0x98).cast::<i32>().read(), 0);
            assert_eq!(fake_vm[0xd8], 1);

            // Destroy all three widgets cleanly via vt0[0] (simulating tab switch in FUN_1422fa620).
            let dtor: extern "system" fn(*mut u8, i32) -> *mut u8 =
                std::mem::transmute(CUSTOM_VT0[0].load(Ordering::Acquire));
            dtor(w_fps, 1);
            dtor(w_ult, 1);
            dtor(w_fp, 1);

            // 3. Vis hook unlocks cond 5 (Mouse), cond 19 (HDR), cond 29 (First-Person)!
            static mut TEST_COND: [u8; 4] = [0, 0, 5, 1];
            extern "system" fn fake_get_attr(_this: *const *const usize, attr_id: u32) -> *const [u8; 4] {
                if attr_id == 0xabcd_1234 {
                    std::ptr::addr_of!(TEST_COND)
                } else {
                    std::ptr::null()
                }
            }
            let attr_vt = [0usize, fake_get_attr as *const () as usize];
            let attr_obj = attr_vt.as_ptr();
            let mut member_data = [0u8; 0x20];
            member_data.as_mut_ptr().cast::<usize>().write(&attr_obj as *const *const usize as usize);
            let mut par_member = [0u8; 0x10];
            par_member.as_mut_ptr().add(8).cast::<*const u8>().write(member_data.as_ptr());
            let mut widget = [0u8; 0x60];
            widget.as_mut_ptr().add(0x40).cast::<*const u8>().write(par_member.as_ptr());

            let vis: extern "system" fn(*mut u8) -> u8 = std::mem::transmute(image.add(0x400));
            for cond in [5u8, 19, 29] {
                TEST_COND = [0, 0, cond, 1];
                widget[0x38] = 2;
                assert_eq!(vis(widget.as_mut_ptr()), 1, "cond {cond} should be unlocked");
                assert_eq!(widget[0x38], 0);
            }
            // cond 5 with exp=0 (Controller) passes through to original (returns 0 in our mock)
            TEST_COND = [0, 0, 5, 0];
            assert_eq!(vis(widget.as_mut_ptr()), 0);

            // 4. ExitGameVisible hook forces dl=1 even when caller passed 0!
            EXIT_GAME_VISIBLE_SEEN.lock().unwrap().clear();
            let run_exit: extern "system" fn(usize) = std::mem::transmute(image.add(0xa00));
            run_exit(0x7777_0000);
            assert_eq!(EXIT_GAME_VISIBLE_SEEN.lock().unwrap().clone(), vec![1]);

            FPS_COUNTER_ENABLED.store(false, Ordering::Release);
            ULTIMATE_EDITION_ENABLED.store(true, Ordering::Release);
            FIRST_PERSON_ENABLED.store(true, Ordering::Release);
            LAST_VIEW_MODE_MGR.store(0, Ordering::Release);
            FP_JUST_EXITED.store(false, Ordering::Release);
            FP_WAS_ACTIVE.store(false, Ordering::Release);
            FP_LOGGED_MODES.store(0, Ordering::Release);
            FP_HEAD_META_PTR.store(0, Ordering::Release);
            VirtualFree(image.cast(), 0, MEM_RELEASE);
        }
    }
}
