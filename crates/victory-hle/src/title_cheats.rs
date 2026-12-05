//! The overlay menu's Cheats tab (`VICTORY_CHEATS`, off by default;
//! `victory_gpu::overlay::feed`): story-mode cheats made by the game's own
//! functions, on the game's own update, only when the user clicks.
//!
//! Every game function and global offset used here is byte-verified at load
//! against the retail build (`CHECKS`, via `victory_loader::same_code`): if a
//! function's bytes differ on another build, only the cheats that depend on it
//! are refused cleanly.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use victory_gpu::overlay::feed::{
    self, Cheat, ClothingCatalog, ClothingEntry, Outcome, TunableEdit, TunableField, TunableGroup, TunableValue,
    VehicleEntry, WeaponEntry, WeatherEntry,
};

use crate::title_settings::peek;

/// `[+0xab56e38]`: the player's ped.
const PLAYER_PED: usize = 0xab5_6e38;
/// `[+0xab760c8]`: the player's (current) vehicle.
const PLAYER_VEHICLE: usize = 0xab7_60c8;
/// The id of an entity, in it.
const ENTITY_ID: usize = 0x9c;
/// Entity fixed/frozen flag byte (`bit 0 = frozen`, verified in `0x1407ecdc0`).
const ENTITY_FROZEN_BYTE: usize = 0xe8;
/// The task queue the game's cheats go to.
const PHASE: i32 = 4;

/// `+0x2e5b80(phase, closure)`: runs the closure on the game's task queue
/// `phase` (at once when the thread has no queues, or is in that phase).
const RUN_IN_PHASE: usize = 0x2e_5b80;
/// `+0xab56e40[phase]`: fallback phase table.
const PHASE_FALLBACK: usize = 0xab5_6e40;
/// Closure copy helper for a 4-byte capture.
const COPY_U32: usize = 0x13b_41f0;
/// Closure copy helper for a 12-byte capture (`ClothingItemId`).
const COPY_12_BYTES: usize = 0x0ac_0700;
/// `ret`.
const NOTHING: usize = 0x4380;

// Health / Wanted / Repair
const HEAL_GUARD: usize = 0x4e3_fa30;
const REFILL_HEALTH: usize = 0x2b8_3c90;
const HEALTH_OF: usize = 0x1a5_96c0;
const SET_WANTED: usize = 0x236_7480;
const WANTED_UP: usize = 0x236_7300;
const WANTED_DOWN: usize = 0x236_7cb0;
const WANTED_OF: usize = 0x4f6_8b80;
const WANTED_LEVEL: usize = 0x5f2c;
const REPAIR_VEHICLE: usize = 0x1d1_b1c0;
const VEHICLE_PARTS: usize = 0x505_72a0;
const REPAIR_PART: usize = 0x3d2_e580;

// Weather
const NEXT_WEATHER: usize = 0x237_20a0;
const WEATHER_SET_IMMEDIATE: usize = 0x237_1e60;
const WEATHER_FIND_BY_HASH: usize = 0x1cd_5210;
const WEATHER_COUNT: usize = 0xab4_5e80;
const WEATHER_TABLE: usize = 0xab4_5eb8;
const WEATHER_FROM: usize = 0xab4_6190;
const WEATHER_TO: usize = 0xab4_6194;
const WEATHER_LOCKED: usize = 0xab4_61ac;

// Clock / Time
const ADVANCE_CLOCK: usize = 0x301_39e0;
const SET_CLOCK_EXACT: usize = 0x1ab_9b20;
const CLOCK_UPDATE: usize = 0x151_20b0;
const CLOCK_TIME: usize = 0xab5_cdd0;
const CLOCK_PAUSED: usize = 0x7f0_28ea;

// Vehicle metadata, localization, spawning & seating
const SPAWN_VEHICLE_CHEAT: usize = 0x301_1d30;
const MODEL_LOOKUP: usize = 0x0b_f810;
const NO_MODEL: u32 = 0x3f_ffff;
const SPAWN_POOL: usize = 0xabb_e8c8;
const VEHMETA_CHECK_SPAWNABLE: usize = 0x00c_6700;
const VEHMETA_STORE: usize = 0xa92_2f30;
const METADATA_POOL_BASE: usize = 0xab8_3ec0;
const TEXT_GET_LOCALIZED: usize = 0x10f_bf80;
const VEHFACTORY_QUEUE_SPAWN: usize = 0x079_20b0;
const STREAMING_REQUEST_LOAD: usize = 0x3b2_5440;
const STREAMING_IS_LOADED: usize = 0x3b2_54c0;
const STREAMING_RELEASE_REQ: usize = 0x52d_56f0;
const SPAWN_DESC_INIT: usize = 0x528_5ab0;
const SPAWN_DESC_CLEANUP1: usize = 0x528_58d0;
const SPAWN_DESC_CLEANUP2: usize = 0x522_4170;
const GET_GROUND_Z: usize = 0x0fd_ba70;
const PLAYER_WORLD_POS: usize = 0x4f9_3c60;
const WARP_PED_INTO_VEHICLE: usize = 0x4c0_3280;
const ENTITY_DELETE_DEFERRED: usize = 0x09e_a7e0;
const RESOLVE_ENTITY_ID: usize = 0x4dd_0bd0;

// Live Clothing / Wardrobe
const PED_CLOTHING_BUCKET: usize = 0x279_9490;
const PED_GENDER_COMPONENT: usize = 0x4e5_9150;
const CLOTHING_BUILD_ID: usize = 0x1a6_78a0;
const CLOTHING_IS_LOADED: usize = 0x036_9730;
const CLOTHING_STREAM_ASYNC: usize = 0x07a_0e80;
const CLOTHING_EQUIP: usize = 0x19e_4e60;
const CLOTHING_REMOVE_ITEM: usize = 0x19e_50c0;
const CLOTHING_REMOVE_OUTFIT: usize = 0x27a_b790;
const OUTFIT_STORE_GET: usize = 0x3e4_ade0;
const CLOTHING_STORE_GET: usize = 0x026_a9e0;
const CLOTHING_GET_CATEGORY: usize = 0x3e4_ada0;
const OUTFIT_STORE: usize = 0xab5_6730;
const CLOTHING_STORE: usize = 0xab5_66c0;
const ITEM_DATABASE: usize = 0xabb_75a0;
const WARDROBE_CATALOG_DB: usize = 0xabb_8e50;
const ITEMDB_UI_LOOKUP: usize = 0x369_dd00;
const ITEMDB_ITEM_LOOKUP: usize = 0x0b1_ed80;
const ITEMDB_BUNDLE_LOOKUP: usize = 0x19a_2fd0;
const CATALOG_GET_CATEGORIES: usize = 0x3e9_b500;
/// Wardrobe catalog root keys in `WARDROBE_CATALOG_DB` (verified in `FUN_142772770`).
const CATALOG_ROOT_MALE: u32 = 0x78a1_6518;
const CATALOG_ROOT_FEMALE: u32 = 0x18a9_3c8a;
/// `CItemDatabase` UI label group types (verified in `FUN_14369dd00`).
const ITEMDB_LABEL_PREFERRED_NAME: u32 = 0x00dc_a6e6;
const ITEMDB_LABEL_NAME: u32 = 0x7318_6832;

// Cash rewards
const PLAYER_INVENTORY: usize = 0x2ed_e700;
const CASH_IN: usize = 0x2ee_6510;
const CASH_ITEM: u32 = 0x7c40_7083;
const CASH_AREAS: [u32; 2] = [0x96f2_de61, 0x545a_a73a];
const GRANT_REWARD: usize = 0x1bd_fa40;
const REWARD_REQUEST: usize = 0x670_ed20;
const REWARD_REASON: u32 = 0x43b7_248b;
const REWARD_PACKAGES: usize = 0xabb_81f8;
const NO_TRANSACTION: usize = 0xab3_cd80;
const CASH_TARGET: i64 = 100_000;
const CASH_MAX_GRANTS: i64 = 20;

// Time scale & World gravity
const TIME_SET_SCALE: usize = 0x3e9_57b0;
const TIME_SCALE_MODE: usize = 0xab7_78b0;
const TIME_SCALE_EFFECTIVE: usize = 0x6df_5b80;
const PHYSICS_SET_GRAVITY: usize = 0x59b_2640;
/// `phSimulator::sm_Gravity` Vec4 (`[gx, gy, gz, 0.0]`, written by `FUN_1459b27d0`).
const PHYSICS_SIM_GRAVITY: usize = 0x6dd_5290;
/// Positive global gravity magnitude (`DAT_146dd5d7c`, read by `FUN_142fe3310` & `FUN_142fe6ff0`).
const PHYSICS_GRAVITY_MAG: usize = 0x6dd_5d7c;
/// `FUN_1442e7440`: ped jump/climb/vault gravity getter reading `DAT_149aa3130` / `DAT_149aa3134`.
const PED_JUMP_GRAVITY_GET: usize = 0x42e_7440;
/// Ped jump trajectory gravity floats (signed, default `-9.8f`), loaded by `FUN_145bd5e90`.
const PED_JUMP_GRAVITY_0: usize = 0x9aa_3130;
const PED_JUMP_GRAVITY_1: usize = 0x9aa_3134;
/// Byte set to `1` once the ped jump tunable block at `DAT_149aa3130` is initialized.
const PED_JUMP_GRAVITY_READY: usize = 0x9aa_3405;
/// `FUN_141fede30(ped_entity_id) -> jump_cfg*` (`ECS_GetComponentSlot33 + 0xcc0`),
/// holding standing/running target jump heights (`+0x00`, `+0x04`) used by
/// `FUN_142fe3310` (`v_z = sqrt(2 * DAT_146dd5d7c * h)`).
const PED_JUMP_CONFIG: usize = 0x1fe_de30;

// Infinite ammo & bottomless clip
const PED_GET_EQUIPPED_WEAPON: usize = 0x0b1_9180;
const VEH_GET_WEAPON: usize = 0x0b1_9100;
const WEAPON_SET_AMMO_IN_CLIP: usize = 0x0df_a360;
/// `FUN_1450ab0d0(ped_entity_id) -> CPedWeaponManager*` (holds `m_bInfiniteAmmo`
/// obfuscated bool at `+0x44c/+0x44d` and `m_bInfiniteAmmoClip` bit 0 at `+0x44e`).
const PED_WEAPON_MGR: usize = 0x50a_b0d0;
/// `FUN_1412e22f0(ped) -> bool`: reads `*(CPedWeaponManager + 0x44e) & 1`.
const PED_HAS_INF_CLIP: usize = 0x12e_22f0;
/// `FUN_1414f2070(CPedInventory*) -> bool`: decodes obfuscated `m_bInfiniteAmmo` at `+0x2bc/+0x2bd`.
const INV_HAS_INF_AMMO: usize = 0x14f_2070;

// Weapon catalog & Give Weapon (`DAT_14a922fc0`, `CPedWeaponInventory::GiveWeapon`, `SET_CURRENT_PED_WEAPON`)
/// `DAT_14a922fc0`: weapon metadata store (`CWeaponInfo` wrapper entries in `g_pMetadataPoolBase`).
const WEAPONMETA_STORE: usize = 0xa92_2fc0;
/// `FUN_140081790(weapon_hash) -> CWeaponMetaEntry*` (reads `DAT_14a922fc0` & `g_pMetadataPoolBase`).
const WEAPON_META_LOOKUP: usize = 0x008_1790;
/// `FUN_1404dd470(ped_entity_id) -> CPedInventory*` (`+0x190` = `CPedWeaponInventory`).
const PED_GET_INVENTORY: usize = 0x04d_d470;
/// `FUN_142ee4c60(weapon_inv, &out_tx, &req, &cb)`: grants weapon + ammo into ped inventory.
const GIVE_WEAPON_TO_INVENTORY: usize = 0x2ee_4c60;
/// `FUN_144aa2e50(ped, weapon_hash, force_in_hand, attach_point, skip_anim, allow_unusable, mode)`: equips weapon.
const SET_CURRENT_PED_WEAPON: usize = 0x4aa_2e50;
/// `FUN_14149e500(ped_weapon_mgr, ammo_hash, 0) -> u32`: returns max ammo capacity for `ammo_hash`.
const WEAPON_MAX_AMMO: usize = 0x149_e500;
/// Transaction reason hash used by `FUN_14296c680` when adding a weapon to a ped.
const GIVE_WEAPON_REASON: u32 = 0x0665_32dd;
/// Sentinel inventory slot hash (`-0x5ededf00`) instructing `FUN_141819a70` to auto-resolve the slot.
const INVENTORY_AUTO_SLOT: u32 = 0xa121_2100;

// Infinite stamina
const ECS_SLOT46: usize = 0x4da_10f0;
const TASK_TREE_FIND: usize = 0x4f3_ea40;
const STAMINA_CHECK: usize = 0x36b_5c20;

// Map GPS waypoint teleport
const GPS_WAYPOINT_GET: usize = 0x0d8_a760;
const GPS_WAYPOINT_ACTIVE: usize = 0x0d8_a770;
const GPS_WAYPOINT_SET: usize = 0x22e_0350;

// Instant full-map Fog-of-War reveal
const FOG_REVEAL_SRC: usize = 0x745_7cb1;
const FOG_REVEAL_DRAW: usize = 0x745_7cd0;
const FOG_DRAW_CHECK: usize = 0x10d_d0f8;
const FOG_SYNC_CHECK: usize = 0x096_3960;

// Live Camera FOV & Free-Cam hook
const CAMERA_VIEWPORT_UPDATE: usize = 0x4a2_47e0;

// Live Tunable Manager (`DAT_14875b708` + `parStructure` reflection)
const TUNABLE_MGR: usize = 0x875_b708;
const TUNABLE_REGISTER: usize = 0x127_9100;
const TUNABLE_GET_PAR_STRUCT: usize = 0x106_8db0;
// RAGE runtime hash-to-name lookup tables (`parStructure` obfuscated names + `atHashString` namespaces)
const PAR_FIND_OBF_NAME: usize = 0x4da_7f20;
const AT_HASH_NS_FIND: usize = 0x4da_8040;
const AT_HASH_NS_TABLES: usize = 0x99f_ed10;
const AT_HASH_NS_INFO: usize = 0x99f_ed18;

/// Periodic tick interval for active toggle cheats (God mode, Never wanted,
/// Vehicle god mode, Infinite ammo, Infinite stamina).
const TICK_EVERY: Duration = Duration::from_millis(120);
/// Sentinel closure ticket for the periodic tick.
const TICK_SENTINEL: u32 = 0xffff_fffe;

/// Fallback cheat vehicle hashes (the 8 dormant game cheat vehicles).
const FALLBACK_VEHICLES: [(u64, &str); 8] = [
    (0x1d27_91ce_e56c_976b, "Cheat Vehicle #7"),
    (0x3b9b_283a_5603_d341, "Cheat Vehicle #8"),
    (0x4e86_41a5_68ee_2d15, "Cheat Vehicle #9"),
    (0x71c4_65a1_4056_5342, "Cheat Vehicle #10"),
    (0xc39f_87f8_ecbd_a3fb, "Cheat Vehicle #11"),
    (0x76e8_a9ba_e0c0_7d92, "Cheat Vehicle #13"),
    (0x53b4_cee6_bf57_a0ac, "Cheat Vehicle #14"),
    (0x10d3_23d5_55ac_74db, "Cheat Vehicle #15"),
];

/// Code of the game's, compared at load: what, where, the bytes (hex).
struct Check {
    what: &'static str,
    at: usize,
    hex: &'static str,
}

const CHECKS: [Check; 92] = [
    // Task queue & closure helpers
    Check {
        what: "task queue",
        at: RUN_IN_PHASE,
        hex: "41565657534883ec484889d78b059a2fb20665488b14255800000089ce488b04c280b808000000007505e8e55d2f0565488b042558000000488b08488b810014",
    },
    Check { what: "closure copy", at: COPY_U32, hex: "4885c974048b028901c3" },
    Check { what: "copy 12 bytes", at: COPY_12_BYTES, hex: "4885c9740c8b4208894108488b02488901c3" },
    Check { what: "empty function", at: NOTHING, hex: "c3" },
    // Player ped global
    Check {
        what: "player ped",
        at: 0x301_19a0,
        hex: "4883ec28488b058d54b4074885c074264883782000741f8b05cf1d93073b05150fef047411e8060b32008b05bc1d93078905020fef044883c428c3",
    },
    // Health
    Check {
        what: "heal cheat",
        at: 0x301_19e0,
        hex: "5657534883ec20488b354a54b4074885f6740f8b8e9c000000e832e0e20184c074084883c4205b5f5ec3",
    },
    Check { what: "heal guard", at: HEAL_GUARD, hex: "564883ec20e84681f7ff4885c0750e4885c00f95c020c84883c4205ec3488b48204889c6e80700000089c14889f0ebdf" },
    Check { what: "health refill", at: REFILL_HEALTH, hex: "4883ec2831d2e8255aedfe4885c0740c4889c14883c428e9046bcefe904883c428c3" },
    Check {
        what: "health component",
        at: HEALTH_OF,
        hex: "56534883ec284889ce8b899c00000089d380f301e867ff5e034885c00f95c108d974184885c0740f488b4020488b40684883c4285b5ec331c0ebf5488b0d2ed70f094889f2e8f6840000ebd7",
    },
    Check { what: "health values", at: 0x186_a7b0, hex: "41565657534883ec48c5f8297c2430c5f829742420c5fa107138c5fa1079404889cee8a91c07ff48" },
    // Wanted
    Check { what: "set wanted level", at: SET_WANTED, hex: "4157415641554154565755534881ecd80100004889ce85d20f84f90000004885f60f84700200008b9e9c000000408aac" },
    Check {
        what: "raise wanted level",
        at: WANTED_UP,
        hex: "4157415641554154565755534883ec584885c90f84540100004889cf8b899c000000e85918c0024885c00f843d0100008b982c5f00004889f931d2e83040f8fd",
    },
    Check { what: "lower wanted level", at: WANTED_DOWN, hex: "4157415641554154565755534883ec584885c90f843e0100004889cf8b899c000000e8a90ec0024885c00f8427010000" },
    Check {
        what: "wanted component",
        at: WANTED_OF,
        hex: "89c82500003e003d00000600753a81e1ffff01000faf0d3163c505488b053663c50583c14a0fb70448483dffff00007417488b0d3063c505480faf81a8040000480381a0040000c331c0c3",
    },
    // Vehicle repair
    Check {
        what: "vehicle repair cheat",
        at: 0x301_1a91,
        hex: "488b3d3046b6074885ff74444889f9e81b97d0fe8b8f9c000000e8f05704024885c0742c8b88c40000004885c97421488bb8c800000048c1e102488d1c894889f9e8a9cad1004883c7144883c3ec75ee",
    },
    Check { what: "vehicle repair", at: REPAIR_VEHICLE, hex: "564883ec204889ce8b899c000000e86de432034885c074084889c1e8e0911d044889f14883c4205ee973a7e403" },
    Check {
        what: "vehicle parts",
        at: VEHICLE_PARTS,
        hex: "89c82500003e003d00000400753a81e1ffff01000faf0d296db605488b052e6db60583c1120fb70448483dffff00007417488b0d286db605480faf812801000048038120010000c331c0c3",
    },
    Check { what: "part repair", at: REPAIR_PART, hex: "c5fa1009e9f7c331fc" },
    // Weather
    Check {
        what: "next weather",
        at: NEXT_WEATHER,
        hex: "565753c5fa1005ed407d08c5fa100d294ec50331c04c8d1dc43d7d08c5f82ec80f96c031d231ff418b848310030000ffc0f735a93d7d08448b151e417d088b353c3e7d084189d18d4eff4589d0428d040131d2f7f64863c2420fb69418a40000004139d175114963d8420fb6941ba40000004139d1746041ffc031d2ffc74489c0f7f64189d039f776c331c0c5f82ec80f97c031d231ff4129c24101f24489d0f7f64189d031c04963d8420fb6941ba40000004139d1741341ffc0ffc04139f0440f44c739f076df4963d84401c131d289c8f7f64863c24489057e407d08420fb68418a4000000890503407d08420fb6841ba40000008905f83f7d085b5f5ec3",
    },
    Check {
        what: "set weather immediate",
        at: WEATHER_SET_IMMEDIATE,
        hex: "56574883ec28390d14407d08764f89d689cfe8c9eaffff89f289f9c70543437d080000000083e202d1eae851e8a1ffc5f057c9b9ffffffff41b001893def427d08893ded427d08893d1f437d08e8feefffff4080e601408835ef427d084883c4285f5ec3",
    },
    Check {
        what: "weather table",
        at: WEATHER_FIND_BY_HASH,
        hex: "8b05be0ce7084885c0741d488b15b60ce7084531c042390cc27505428b4cc20449ffc04c39c075ed8b15420ce708b8ffffffff4885d2741b4c8b0d690ce7084531c0413909740d49ffc04983c1384c39c275efc34489c0c3",
    },
    // Clock
    Check {
        what: "advance clock",
        at: ADVANCE_CLOCK,
        hex: "4156565755534883ec304489c689d789cb4c8d7424204c89f189da4189f84189f1e8ba7dea01488d0dc393b407e87e7eea014c89f189c5e8747eea0139e87d11488d0d9993b407ba01000000e87f96190289d989fa4189f0e8e3feffff904883c4305b5d5f5e415ec3",
    },
    Check { what: "set clock thunk", at: 0x301_3920, hex: "e9fb61aafe" },
    Check {
        what: "set clock",
        at: SET_CLOCK_EXACT,
        hex: "5657534883ec50c5fc100591320a094589c14189d089ca488d742430488d0d8d320a09488d3d76320a09c5fc1106c744242000000000c5f877e8c21b4003c605",
    },
    Check {
        what: "clock update",
        at: CLOCK_UPDATE,
        hex: "565755534883ec58c5f8297c2440c5f829742430c60565dfdc0700e8200e0eff488d0de9ac6409bab207000089c6e8ddfce30389c32b0509089f06c5fa2ac0c5fa593d197dc404890593888607e89e23b2ff89c789c0803dd3c16a0900891de1079f06c4e1f22af0c5c259c6c5fa1105940505077539e87595a60384c07530803dabc16a09007527e85317b00184c07512833d94079f06017409803d99079f06017521",
    },
    // Vehicle spawning, metadata, ground Z, warp into vehicle, entity delete
    Check {
        what: "vehicle spawner",
        at: SPAWN_VEHICLE_CHEAT,
        hex: "564881ece0070000c5f829b424d0070000488d74242c4531c04889f2c706ffff3f00e8b9da0afd8b06f7d0a9ffff3f000f8420020000e835fcffff8b0dbf14a803e85aeedb014885c074144889c131d2e85b8a9dfd810da114a803ffff0100488b0532cbba078b480c2b481083f9050f82e10100008b54242c488d7424284889f1e88a36b1004889f1e80237b10084c00f84b6010000488b056b50b407",
    },
    Check {
        what: "model lookup",
        at: MODEL_LOOKUP,
        hex: "565755534885c9744b448b15b46461074d85d2743f4989d14889c831d249f7f24c8d1599646107486bd258428b44120c4885c0741f4a8d54120848c1e0034c8b",
    },
    Check {
        what: "vehicle metadata store",
        at: VEHMETA_CHECK_SPAWNABLE,
        hex: "56488b1528c8850a4885d20f94c04885c9410f94c04108c00f85ab000000807a20017506807a2101753e8b42144885c00f8493000000488b52184c8b057fd7ab0a",
    },
    Check {
        what: "localized text",
        at: TEXT_GET_LOCALIZED,
        hex: "4883ec284189d089ca488d4c242048b800000000ffffffff488901e8509da8ff",
    },
    Check {
        what: "vehicle factory spawn",
        at: VEHFACTORY_QUEUE_SPAWN,
        hex: "4881ec88000000c4c17c10014c8d4c2460c4c17c1101c5fc1002488d542440c5fc1102c5fc1001488d4c2420c5fc1101",
    },
    Check {
        what: "streaming request load",
        at: STREAMING_REQUEST_LOAD,
        hex: "564883ec60895424484889cef7d266c7010000f7c2ffff3f00744d488d442450c5f857c04c8d4c244c4c8d057c62fc06",
    },
    Check { what: "streaming is loaded", at: STREAMING_IS_LOADED, hex: "e92b2b6c01" },
    Check {
        what: "streaming release",
        at: STREAMING_RELEASE_REQ,
        hex: "564883ec200fb701a9ff3f000075064883c4205ec34889cee8c3a320fb66c706",
    },
    Check {
        what: "spawn desc init",
        at: SPAWN_DESC_INIT,
        hex: "5657534883ec30c5f82974242031c0c5f857c04889ce880148894108806110fec7411816cf8fe3c7411cffffffffc5f8",
    },
    Check {
        what: "spawn desc cleanup1",
        at: SPAWN_DESC_CLEANUP1,
        hex: "564883ec20488b41404885c0750e48c74140000000004883c4205ec34c8b0048",
    },
    Check { what: "spawn desc cleanup2", at: SPAWN_DESC_CLEANUP2, hex: "4885c90f8507000000c3" },
    Check {
        what: "get ground z",
        at: GET_GROUND_Z,
        hex: "41565657534881ec080e0000c578298424f00d0000c5f829bc24e00d0000c5f829b424d00d0000c4637921c110c4e339",
    },
    Check {
        what: "player world pos",
        at: PLAYER_WORLD_POS,
        hex: "4883ec38488b05cd31bc054889ca4885c0741bc5f8284070488d4c2420c5f829442420e808fbe2ff904883c438c3",
    },
    Check {
        what: "warp ped into vehicle",
        at: WARP_PED_INTO_VEHICLE,
        hex: "41574156565755534883ec384489cd4589c64889d64989cfe8a3dff5fc4885c00f84d3000000418b9f9c0000004889c7",
    },
    Check {
        what: "delete entity",
        at: ENTITY_DELETE_DEFERRED,
        hex: "564883ec204889ce8b899c000000e84dbb3c044885c07412f00fbaa8a4060000",
    },
    Check {
        what: "resolve entity id",
        at: RESOLVE_ENTITY_ID,
        hex: "89c825ffff01003dffff0100744fba110500004c8d05d6dbde05c4e268f7d149",
    },
    // Live Clothing / Wardrobe
    Check {
        what: "ped clothing bucket",
        at: PED_CLOTHING_BUCKET,
        hex: "564883ec2031d24531c031f6e86f6392fd4885c0740e81b8640200007606a7f6400f95c689f04883c4205ec3",
    },
    Check {
        what: "clothing build id",
        at: CLOTHING_BUILD_ID,
        hex: "565755534883ec284489c58911c741040000000066c7410900034889cec6410bff4489c389d740c0e504408869084489",
    },
    Check {
        what: "clothing is loaded",
        at: CLOTHING_IS_LOADED,
        hex: "56574883ec288339000f84b0000000488d7424204889ca4889f1e821da7d008b",
    },
    Check {
        what: "clothing stream async",
        at: CLOTHING_STREAM_ASYNC,
        hex: "56574883ec784c89c84c8b8c24b80000004889cf488b8c24b00000004889d6488d542450c4c17c10014c8d4c2430c5fc",
    },
    Check {
        what: "clothing equip",
        at: CLOTHING_EQUIP,
        hex: "5657534881ec90000000488bb424d8000000488b8424d00000004c8d5424704c8d5c2450c5fc1006c4c17c1102c5fc10",
    },
    Check {
        what: "clothing remove item",
        at: CLOTHING_REMOVE_ITEM,
        hex: "565755534883ec284489c389d689cde8dc3260ff4885c0742389e94889c7e86d",
    },
    Check {
        what: "clothing remove outfit",
        at: CLOTHING_REMOVE_OUTFIT,
        hex: "5657534883ec2089d689cbe810cc83fe4885c0741f89d94889c7e8a1d96a0244",
    },
    Check { what: "outfit store", at: OUTFIT_STORE_GET, hex: "0fb6c1488d0440c1e0044803053fb9d006c3" },
    Check {
        what: "clothing store",
        at: CLOTHING_STORE_GET,
        hex: "56534883ec2889cb488d0d299c66094889d6e849a1d9ff488b05c2bc8e0a0fb6",
    },
    Check {
        what: "clothing category walk",
        at: CLOTHING_GET_CATEGORY,
        hex: "56534883ec284889ce89d389d14489c2e8fbb121fc4885c074128b481885c9750d8b500485d2740489d9ebe431c9890e",
    },
    Check {
        what: "ped gender component",
        at: PED_GENDER_COMPONENT,
        hex: "89c82500003e003d00000600753a81e1ffff01000faf0d615dd605488b05665dd60583c1120fb70448483dffff000074",
    },
    Check {
        what: "itemdb ui lookup",
        at: ITEMDB_UI_LOOKUP,
        hex: "5657534883ec204889ce4889d14889d7e86b01000089c3e8f40b2afd84c0740b89d9e8a9bac9ff84c07563488b056e9851074885c074570fb790180100004885",
    },
    Check {
        what: "itemdb item lookup",
        at: ITEMDB_ITEM_LOOKUP,
        hex: "56574883ec2889d64889cfe880fbe1ff84c0741389f1e835aa81024885ff0f94c108c17407eb514885ff744c0fb74f60",
    },
    Check {
        what: "itemdb bundle lookup",
        at: ITEMDB_BUNDLE_LOOKUP,
        hex: "564885c97459440fb741784d85c0744f488b49704d89c14889c84d89ca49d1ea4d89d34c89d649c1e30548f7d64e8d5c",
    },
    Check {
        what: "wardrobe catalog db",
        at: CATALOG_GET_CATEGORIES,
        hex: "4157415641554154565755534883ec58488b0539d9d1064885c0751631ff4889f84883c4585b5d5f5e415c415d415e41",
    },
    // Cash reward path
    Check { what: "player inventory", at: PLAYER_INVENTORY, hex: "488b053187c7074885c0740b8b889c000000e959ed5ffd31c0c3" },
    Check { what: "cash count", at: CASH_IN, hex: "564883ec2089d689ca488b0db8c6a307e8aba6fdff4889c189f24883c4205ee90c000000" },
    Check { what: "cash item", at: 0x2ee_6540, hex: "4189d0ba8370407ce9b389c3fd" },
    Check {
        what: "reward grant",
        at: GRANT_REWARD,
        hex: "41565657534883ec284d89ce4c89c74889d64889cbe886643f0384c074154889d9e8fa9754fe4883380074254883780800741e458a0e4889d94889f24989f84180c9024883c4285b5f5e415ee91f0000008b05e9d2f50889064883c4285b5f5e415ec3",
    },
    Check {
        what: "reward transaction",
        at: 0x1bd_fab0,
        hex: "41574156415541545657534881ec80000000c5f82974247044884c242f4889cfc5c857f64889d6498b4008498b480d488944243848894c243d488d0d30f2b204",
    },
    Check {
        what: "reward lookup",
        at: 0x31_2600,
        hex: "4885c9744c440fb741204d85c07442488b49184d89c24d89c14889c849d1e94d6bd97042391418730b49f7d14a8d4418704d01d14d89ca4d85c97fe04d6bc0704c01c14839c87409391075054883c008c331c0c3",
    },
    Check {
        what: "reward request",
        at: 0x332_fe45,
        hex: "488b0dac8388074889c389ea488d05c8ee3d03c5f857c048c744243000000000c74424388b24b743c644243c004889442428896c2440c5fc11442444c744246400000000c5f877e86f27fefc4885c0",
    },
    Check {
        what: "reward package",
        at: 0x1ce_8d10,
        hex: "4157415641554154565755534881ec98010000c5f829b42480010000488d05eddbec084889cf4d89ce4c89c689d548898424880000008b591889d9e870641e018b1085d274244889f1c5f828b424800100004881c4980100005b5d5f5e415c415d415e415fe986ce1c01488b0d77f4ec0889dae8789862fe4885c00f84f80600",
    },
    // Time scale & World gravity
    Check {
        what: "time set scale",
        at: TIME_SET_SCALE,
        hex: "4883ec18c5f8293424803db82aa60500757bc5fa11052a31f402833ddf20ce0600c5fa10351731f402c5fa102d1731f4",
    },
    Check {
        what: "physics set gravity",
        at: PHYSICS_SET_GRAVITY,
        hex: "c5f82801c5e857d2c4e2791825b7486100c5f859c8c4e3710cca08c5f37cc9c5f37cc9c5f852d1c5e859dac5e059d9c4",
    },
    Check {
        what: "ped jump gravity",
        at: PED_JUMP_GRAVITY_GET,
        hex: "4883ec28b9f906c6b0e82252b400488d0ddfbc7b05488d15d4bc7b0584c0480f",
    },
    Check {
        what: "ped jump config",
        at: PED_JUMP_CONFIG,
        hex: "4883ec28e80787db02488d88c00c00004885c0480f45c148",
    },
    // Infinite ammo & bottomless clip
    Check {
        what: "equipped weapon",
        at: PED_GET_EQUIPPED_WEAPON,
        hex: "56574883ec288bb19c0000004889cf89f1e88a835c044885c07422488b8088000000488d1557d7090a4885c0480f45d0",
    },
    Check {
        what: "vehicle weapon",
        at: VEH_GET_WEAPON,
        hex: "56574883ec2831c04885d2740a48833db3cf050a0075074883c4285f5ec34c89ce4c89c7e8a71042044885c07417488b",
    },
    Check {
        what: "set ammo in clip",
        at: WEAPON_SET_AMMO_IN_CLIP,
        hex: "41574156565755534883ec28f681cb110000020f84a50000000fb78130030000448b8938030000448bb1a01100004889",
    },
    Check {
        what: "ped weapon manager",
        at: PED_WEAPON_MGR,
        hex: "4883ec28e8170000004885c07409488b40184883c428c331",
    },
    Check {
        what: "ped infinite clip flag",
        at: PED_HAS_INF_CLIP,
        hex: "4883ec284885c9742580793003751f8b899c000000e8c68ddc034885c0740f8a884e0400",
    },
    Check {
        what: "inventory infinite ammo flag",
        at: INV_HAS_INF_AMMO,
        hex: "534883ec204889c88a89bd0200008a98bc020000d0c130cb80e103c0c30480c1",
    },
    // Infinite stamina
    Check {
        what: "ecs slot 46",
        at: ECS_SLOT46,
        hex: "89c82500003e003d00000600753a81e1ffff01000faf0dc1dde105488b05c6dde10583c1460fb70448483dffff000074",
    },
    Check {
        what: "task tree find",
        at: TASK_TREE_FIND,
        hex: "448b41104183f8ff0f851200000031c0c3cccccccccccccccccccccccccccccc8b05f257cf024c8d0da365a10548c1e0",
    },
    Check {
        what: "stamina check",
        at: STAMINA_CHECK,
        hex: "56574883ec284889ce488b89f00100004885c974664889d7ba43010000e87e3a4ffe488b8ef0010000ba44010000e86d",
    },
    // Map GPS waypoint teleport
    Check {
        what: "gps waypoint get",
        at: GPS_WAYPOINT_GET,
        hex: "488b05011b7706c3cccccccccccccccc",
    },
    Check {
        what: "gps waypoint active",
        at: GPS_WAYPOINT_ACTIVE,
        hex: "48837908000f95c00a412ec3cccccccc",
    },
    Check {
        what: "gps waypoint set",
        at: GPS_WAYPOINT_SET,
        hex: "41574156565755534883ec78c5f8297c2460c5f829742450488b41084c89c34889ce488d79084885c0743d80b84a0100",
    },
    // Fog-of-War reveal
    Check {
        what: "fog draw",
        at: FOG_DRAW_CHECK,
        hex: "c5f82e35d89dee04448a2dc9ab37060f92c04180f5014120c5eb034531edc5f8",
    },
    Check {
        what: "fog sync",
        at: FOG_SYNC_CHECK,
        hex: "5c43af068a054743af0688056043af064863057143af064885c07e1b488b0d5d",
    },
    // Live Camera FOV & Free-Cam hook
    Check {
        what: "camera viewport update",
        at: CAMERA_VIEWPORT_UPDATE,
        hex: "41565657534883ec48c5f8297424304c89c64889d34889cf4885d2740b488b034889d9ff5020eb0231c04889f1488986",
    },
    // Live Tunable Manager
    Check {
        what: "tunable register",
        at: TUNABLE_REGISTER,
        hex: "41565657534883ec284889cb488b0df5254e074489c64889d74885c97519b918000000e808e0d1034889c14885c0751e",
    },
    Check {
        what: "tunable par struct",
        at: TUNABLE_GET_PAR_STRUCT,
        hex: "4885c97407488b0148ff6010488b058dd0d805c3cccccccc",
    },
    Check {
        what: "par obf name lookup",
        at: PAR_FIND_OBF_NAME,
        hex: "448b05b1ebbf0431c04585c0747385c9746f41ffc8488b05a4ebbf044489c221ca4989d149c1e104468b0c084585c941",
    },
    Check {
        what: "at hash namespace find",
        at: AT_HASH_NS_FIND,
        hex: "4157415641554154565755534883ec588954242c85d20f848c00000065488b04255800000089ce4c8b20498b8424b810",
    },
    // Give Weapons & Live Weapon Catalog
    Check {
        what: "weapon meta lookup",
        at: WEAPON_META_LOOKUP,
        hex: "4157415641545657534883ec2885c90f84f5000000488b1514188a0a4885d20f84e5000000807a200189ce7506807a210175418b42144885c00f84cb00000048",
    },
    Check {
        what: "ped get inventory",
        at: PED_GET_INVENTORY,
        hex: "4883ec28e8170000004885c07409488b40184883c428c331c0ebf7",
    },
    Check {
        what: "give weapon to inventory",
        at: GIVE_WEAPON_TO_INVENTORY,
        hex: "4157415641554154565755534881ecd80000004c89c74989d64c8d4424484c89ce4989cf4889fa49c70000000000e88dfcffff84c00f84a9010000408aaf8100",
    },
    Check {
        what: "set current ped weapon",
        at: SET_CURRENT_PED_WEAPON,
        hex: "41574156565755534883ec284885c90f84990000004889cf8b899c0000004489ce4489c389d5e8558260004885c0747e4889f989eae8e6bb04fd4885c0746f49",
    },
    Check {
        what: "weapon max ammo",
        at: WEAPON_MAX_AMMO,
        hex: "56574881ec98000000488d051084710989d648c74424200000000048894424284d85c075174889cf89f131d2e89fb9e9014889f94989c04885c0745b488d7c24",
    },
];

/// The checks every cheat needs (the queue and the player).
const ALWAYS: [&str; 4] = ["task queue", "closure copy", "empty function", "player ped"];

/// The checks of each cheat besides [`ALWAYS`].
fn needs(cheat: Cheat) -> &'static [&'static str] {
    match cheat {
        Cheat::Heal | Cheat::GodMode(_) => &["heal cheat", "heal guard", "health refill", "health component", "health values"],
        Cheat::ClearWanted | Cheat::NeverWanted(_) => &["set wanted level", "wanted component", "raise wanted level"],
        Cheat::WantedUp => &["raise wanted level", "wanted component"],
        Cheat::WantedDown => &["lower wanted level", "wanted component", "raise wanted level"],
        Cheat::RepairVehicle | Cheat::VehicleGodMode(_) => &["vehicle repair cheat", "vehicle repair", "vehicle parts", "part repair"],
        Cheat::FlipVehicle => &["vehicle repair cheat"],
        Cheat::DeleteVehicle => &["vehicle repair cheat", "delete entity", "resolve entity id"],
        Cheat::WarpIntoLastVehicle => &["warp ped into vehicle", "resolve entity id"],
        Cheat::NextWeather => &["next weather"],
        Cheat::SetWeather { .. } => &["set weather immediate", "weather table"],
        Cheat::SetHour(_) | Cheat::SetTime { .. } => &["advance clock", "set clock thunk", "set clock"],
        Cheat::FreezeTime(_) => &["clock update"],
        Cheat::SetTimeScale(_) => &["time set scale"],
        Cheat::SetGravity(_) => &["physics set gravity", "ped jump gravity", "ped jump config"],
        Cheat::InfiniteAmmo(_) => &[
            "equipped weapon",
            "vehicle weapon",
            "set ammo in clip",
            "ped weapon manager",
            "ped infinite clip flag",
            "inventory infinite ammo flag",
        ],
        Cheat::InfiniteStamina(_) => &["ecs slot 46", "task tree find", "stamina check"],
        Cheat::TeleportWaypoint => &["gps waypoint get", "gps waypoint active", "gps waypoint set", "get ground z"],
        Cheat::RevealMap(_) => &["fog draw", "fog sync"],
        Cheat::FreeCam(_) => &["camera viewport update"],
        Cheat::TeleportToFreeCam => &["camera viewport update"],
        Cheat::RefreshTunables => &["tunable register", "tunable par struct", "par obf name lookup", "at hash namespace find"],
        Cheat::ApplyTunableEdit => &["tunable register", "tunable par struct"],
        Cheat::SpawnVehicle { .. } => &[
            "vehicle spawner",
            "model lookup",
            "vehicle factory spawn",
            "streaming request load",
            "streaming is loaded",
            "streaming release",
            "spawn desc init",
            "spawn desc cleanup1",
            "spawn desc cleanup2",
            "get ground z",
            "player world pos",
            "warp ped into vehicle",
        ],
        Cheat::GiveWeapon { .. } => &[
            "weapon meta lookup",
            "ped get inventory",
            "give weapon to inventory",
            "set current ped weapon",
            "weapon max ammo",
            "ped weapon manager",
            "itemdb item lookup",
            "reward grant",
        ],
        Cheat::AddCash => &[
            "player inventory",
            "cash count",
            "cash item",
            "reward grant",
            "reward transaction",
            "reward lookup",
            "reward request",
            "reward package",
        ],
        Cheat::EquipClothing { .. } => &[
            "ped clothing bucket",
            "clothing build id",
            "clothing is loaded",
            "clothing stream async",
            "clothing equip",
            "copy 12 bytes",
        ],
        Cheat::RemoveClothing { .. } => &["clothing remove item", "clothing remove outfit"],
        Cheat::RefreshCatalogs => &[
            "vehicle metadata store",
            "weapon meta lookup",
            "localized text",
            "weather table",
            "ped clothing bucket",
            "ped gender component",
            "outfit store",
            "clothing store",
            "clothing category walk",
            "itemdb ui lookup",
            "itemdb item lookup",
            "itemdb bundle lookup",
            "wardrobe catalog db",
            "model lookup",
        ],
    }
}

/// `hex` as bytes.
fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2).filter_map(|i| u8::from_str_radix(hex.get(2 * i..2 * i + 2)?, 16).ok()).collect()
}

/// `n` bytes of our own process at `at`, if they can be read.
fn read(at: usize, n: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut out = vec![0u8; n];
    let mut done = 0usize;
    // SAFETY: the kernel copies at most `n` bytes into `out`, and fails
    // where there is nothing to read.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), at as *const _, out.as_mut_ptr().cast(), n, &mut done) };
    (ok != 0 && done == n).then_some(out)
}

/// Read a null-terminated UTF-8/ASCII C string safely via `ReadProcessMemory`.
fn read_cstr(ptr: usize, max_len: usize) -> Option<String> {
    if ptr == 0 {
        return None;
    }
    // Read in small chunks so we never fail across a page boundary.
    let mut buf = Vec::with_capacity(max_len.min(128));
    let mut off = 0usize;
    while off < max_len {
        let chunk = (max_len - off).min(32);
        let Some(bytes) = read(ptr + off, chunk) else {
            if off == 0 {
                return None;
            }
            break;
        };
        if let Some(nul) = bytes.iter().position(|&b| b == 0) {
            buf.extend_from_slice(&bytes[..nul]);
            break;
        }
        buf.extend_from_slice(&bytes);
        off += chunk;
    }
    if buf.is_empty() {
        return None;
    }
    let s = String::from_utf8_lossy(&buf).trim().to_owned();
    if s.is_empty() || s.eq_ignore_ascii_case("NULL") {
        None
    } else {
        Some(s)
    }
}

/// Whether the game's code at `at` is `expected` as the loader left it.
fn same_code(at: usize, expected: &[u8]) -> Result<(), Option<usize>> {
    let live = read(at, expected.len()).ok_or(None)?;
    if victory_loader::same_code(&live, expected) {
        return Ok(());
    }
    Err(live.iter().zip(expected).position(|(a, b)| a != b))
}

/// Whether each cheat can be made in the image at `base`.
fn verify(base: usize) -> Vec<(Cheat, Result<(), String>)> {
    let mut differ: Vec<&str> = Vec::new();
    for c in &CHECKS {
        let skip = if c.at == RUN_IN_PHASE && victory_loader::queue_hook::hooked() == Some(Ok(())) {
            victory_loader::queue_hook::PROLOGUE.len()
        } else if c.at == CAMERA_VIEWPORT_UPDATE && victory_loader::camera_hook::hooked() == Some(Ok(())) {
            victory_loader::camera_hook::PROLOGUE.len()
        } else {
            0
        };
        if let Err(at) = same_code(base + c.at + skip, &bytes(c.hex)[skip..]).map_err(|at| at.map(|o| o + skip)) {
            let first = at.map_or("not readable".to_owned(), |o| format!("first difference at +{o:#x}"));
            tracing::info!(what = c.what, at = format_args!("{:#x}", c.at), first = %first, "title cheats: the game's code differs from the expected");
            differ.push(c.what);
        }
    }
    Cheat::ALL
        .iter()
        .map(|&cheat| {
            let bad: Vec<&str> = ALWAYS.iter().chain(needs(cheat)).copied().filter(|n| differ.contains(n)).collect();
            let allowed = if bad.is_empty() {
                Ok(())
            } else {
                Err(format!("Not offered: the game's code is not the one expected ({}; another build of the game?).", bad.join(", ")))
            };
            (cheat, allowed)
        })
        .collect()
}

/// Standard RAGE case-insensitive Jenkins One-At-A-Time 32-bit hash.
fn joaat(s: &str) -> u32 {
    let mut h = 0u32;
    for b in s.bytes() {
        let c = b.to_ascii_lowercase();
        h = h.wrapping_add(u32::from(c));
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Known RAGE / GTA weather type names matched against `g_pWeatherTypeTable` hashes.
const KNOWN_WEATHER_NAMES: &[&str] = &[
    "EXTRASUNNY",
    "CLEAR",
    "CLOUDS",
    "SMOG",
    "FOGGY",
    "OVERCAST",
    "RAIN",
    "THUNDER",
    "CLEARING",
    "NEUTRAL",
    "SNOW",
    "BLIZZARD",
    "SNOWLIGHT",
    "XMAS",
    "HALLOWEEN",
    "SUNNY",
    "HIGHPRESSURE",
    "MISTY",
    "DRIZZLE",
    "SHOWER",
    "HURRICANE",
    "TROPICALSTORM",
    "TROPICAL_STORM",
    "SQUALL",
    "GALE",
    "WINDY",
    "SANDSTORM",
    "SLEET",
    "HAIL",
    "STORMY",
    "STORM",
    "HUMID",
    "HAZY",
    "HAZE",
    "FOG",
    "MIST",
    "RAIN_LIGHT",
    "RAIN_HEAVY",
    "LIGHT_RAIN",
    "HEAVY_RAIN",
    "THUNDERSTORM",
    "PARTLY_CLOUDY",
    "MOSTLY_CLOUDY",
    "MOSTLY_CLEAR",
    "OVERCASTDARK",
    "CLOUDS_HIGH",
    "CLEAR_NIGHT",
    "SUNNY_WINDY",
    "RAIN_STORM",
    "THUNDER_STORM",
    "DOWNPOUR",
    "MONSOON",
    "HEATWAVE",
    "SCORCHING",
    "BREEZY",
    "BREEZE",
    "CALM",
    "FAIR",
    "FINE",
    "DRY",
    "WET",
    "LIGHTNING",
    "CYCLONE",
    "TYPHOON",
    "SUPERCELL",
    "SPRINKLE",
    "SHOWERS",
    "SCATTERED_SHOWERS",
    "ISOLATED_THUNDERSTORMS",
    "SWAMP_FOG",
    "COASTAL_FOG",
    "MORNING_FOG",
    "DENSE_FOG",
    "MORNING_MIST",
    "INTERIOR",
    "UNDERWATER",
    "SPACE",
    "TEST",
    "DEFAULT",
];

/// Known clothing category names matched against `item + 0x18` hashes.
const KNOWN_CLOTHING_CATEGORIES: &[(&str, &str)] = &[
    ("HEAD", "Head"),
    ("HAIR", "Hair"),
    ("BEARD", "Facial Hair"),
    ("FACIAL_HAIR", "Facial Hair"),
    ("HAT", "Hats"),
    ("HATS", "Hats"),
    ("HEADWEAR", "Headwear"),
    ("GLASSES", "Eyewear"),
    ("EYEWEAR", "Eyewear"),
    ("MASK", "Masks"),
    ("MASKS", "Masks"),
    ("NECK", "Neckwear"),
    ("NECKWEAR", "Neckwear"),
    ("NECKLACE", "Necklaces"),
    ("SCARF", "Scarves"),
    ("EARRINGS", "Earrings"),
    ("TORSO", "Tops"),
    ("TOP", "Tops"),
    ("TOPS", "Tops"),
    ("UPPER", "Tops"),
    ("SHIRT", "Shirts"),
    ("SHIRTS", "Shirts"),
    ("TSHIRT", "T-Shirts"),
    ("JACKET", "Jackets"),
    ("JACKETS", "Jackets"),
    ("COAT", "Coats"),
    ("COATS", "Coats"),
    ("OUTERWEAR", "Outerwear"),
    ("VEST", "Vests"),
    ("VESTS", "Vests"),
    ("HOODIE", "Hoodies"),
    ("SWEATER", "Sweaters"),
    ("DRESS", "Dresses"),
    ("DRESSES", "Dresses"),
    ("SUIT", "Suits"),
    ("SUITS", "Suits"),
    ("FULLBODY", "Full Body"),
    ("OUTFIT", "Outfits"),
    ("PANTS", "Pants"),
    ("BOTTOM", "Bottoms"),
    ("BOTTOMS", "Bottoms"),
    ("LOWER", "Bottoms"),
    ("SHORTS", "Shorts"),
    ("SKIRT", "Skirts"),
    ("SKIRTS", "Skirts"),
    ("JEANS", "Jeans"),
    ("FEET", "Footwear"),
    ("FOOTWEAR", "Footwear"),
    ("SHOE", "Shoes"),
    ("SHOES", "Shoes"),
    ("BOOTS", "Boots"),
    ("SOCKS", "Socks"),
    ("GLOVES", "Gloves"),
    ("HANDS", "Hands"),
    ("WATCH", "Watches"),
    ("WATCHES", "Watches"),
    ("WRIST", "Wristwear"),
    ("BRACELET", "Bracelets"),
    ("RING", "Rings"),
    ("RINGS", "Rings"),
    ("BAG", "Bags"),
    ("BAGS", "Bags"),
    ("BACKPACK", "Backpacks"),
    ("BELT", "Belts"),
    ("BELTS", "Belts"),
    ("ACCESSORY", "Accessories"),
    ("ACCESSORIES", "Accessories"),
    ("ACCS", "Accessories"),
    ("UNDERWEAR", "Underwear"),
    ("SWIMWEAR", "Swimwear"),
    ("MAKEUP", "Makeup"),
    ("COSMETICS", "Cosmetics"),
    ("TATTOO", "Tattoos"),
    ("TATTOOS", "Tattoos"),
    ("ARMOR", "Armor"),
    ("PARACHUTE", "Parachute"),
    ("PLCLTHHEAD", "Head"),
    ("PLCLTHFEET", "Footwear"),
    ("PLCLTHACCS", "Accessories"),
    ("PLCLTHTOPS", "Tops"),
    ("PLCLTHBOTTOMS", "Bottoms"),
    ("PLCLTHCOSMETICS", "Cosmetics"),
    ("PLCLTHHAIR", "Hair"),
    ("PLCLTHOUTFIT", "Outfits"),
    ("CLOTHING_TOP", "Tops"),
    ("CLOTHING_BOTTOM", "Bottoms"),
    ("CLOTHING_SHOES", "Shoes"),
    ("CLOTHING_HAT", "Hats"),
    ("CLOTHING_GLASSES", "Eyewear"),
    ("CLOTHING_ACCESSORY", "Accessories"),
    ("CLOTHING_JACKET", "Jackets"),
    ("CLOTHING_SHIRT", "Shirts"),
    ("CLOTHING_PANTS", "Pants"),
    ("CLOTHING_BAG", "Bags"),
    ("CLOTHING_GLOVES", "Gloves"),
    ("CLOTHING_MASK", "Masks"),
    ("CLOTHING_WATCH", "Watches"),
    ("CLOTHING_JEWELRY", "Jewelry"),
    ("JEWELRY", "Jewelry"),
];

/// Generic RAGE weapon group / category identifiers matched against `CWeaponInfo`
/// group hashes and `CItemDatabase` category/group hashes.
const KNOWN_WEAPON_CATEGORIES: &[(&str, &str)] = &[
    ("GROUP_PISTOL", "Pistols"),
    ("GROUP_REVOLVER", "Pistols"),
    ("GROUP_SMG", "SMGs"),
    ("GROUP_RIFLE", "Rifles"),
    ("GROUP_ASSAULT_RIFLE", "Rifles"),
    ("GROUP_CARBINE", "Rifles"),
    ("GROUP_REPEATER", "Rifles"),
    ("GROUP_SHOTGUN", "Shotguns"),
    ("GROUP_SNIPER", "Sniper Rifles"),
    ("GROUP_MG", "Machine Guns"),
    ("GROUP_HEAVY", "Heavy"),
    ("GROUP_LAUNCHER", "Heavy"),
    ("GROUP_THROWN", "Throwables"),
    ("GROUP_THROWABLE", "Throwables"),
    ("GROUP_MELEE", "Melee"),
    ("GROUP_UNARMED", "Unarmed"),
    ("GROUP_BOW", "Bows"),
    ("GROUP_STUNGUN", "Special"),
    ("GROUP_FIREEXTINGUISHER", "Tools"),
    ("GROUP_PETROLCAN", "Tools"),
    ("GROUP_DIGISCANNER", "Tools"),
    ("GROUP_NIGHTVISION", "Gear"),
    ("GROUP_PARACHUTE", "Gear"),
    ("WEAPON_GROUP_PISTOL", "Pistols"),
    ("WEAPON_GROUP_REVOLVER", "Pistols"),
    ("WEAPON_GROUP_SMG", "SMGs"),
    ("WEAPON_GROUP_RIFLE", "Rifles"),
    ("WEAPON_GROUP_SHOTGUN", "Shotguns"),
    ("WEAPON_GROUP_SNIPER", "Sniper Rifles"),
    ("WEAPON_GROUP_MG", "Machine Guns"),
    ("WEAPON_GROUP_HEAVY", "Heavy"),
    ("WEAPON_GROUP_THROWN", "Throwables"),
    ("WEAPON_GROUP_MELEE", "Melee"),
    ("WEAPON_GROUP_UNARMED", "Unarmed"),
    ("WEAPON_CATEGORY_PISTOL", "Pistols"),
    ("WEAPON_CATEGORY_REVOLVER", "Pistols"),
    ("WEAPON_CATEGORY_SMG", "SMGs"),
    ("WEAPON_CATEGORY_RIFLE", "Rifles"),
    ("WEAPON_CATEGORY_ASSAULT_RIFLE", "Rifles"),
    ("WEAPON_CATEGORY_SHOTGUN", "Shotguns"),
    ("WEAPON_CATEGORY_SNIPER", "Sniper Rifles"),
    ("WEAPON_CATEGORY_MG", "Machine Guns"),
    ("WEAPON_CATEGORY_HEAVY", "Heavy"),
    ("WEAPON_CATEGORY_LAUNCHER", "Heavy"),
    ("WEAPON_CATEGORY_THROWN", "Throwables"),
    ("WEAPON_CATEGORY_THROWABLE", "Throwables"),
    ("WEAPON_CATEGORY_MELEE", "Melee"),
    ("WEAPON_CATEGORY_UNARMED", "Unarmed"),
    ("WEAPON_CATEGORY_BOW", "Bows"),
    ("WEAPON_CATEGORY_TOOL", "Tools"),
    ("WEAPON_CATEGORY_KIT", "Tools"),
    ("WEAPON_CATEGORY_SPECIAL", "Special"),
    ("PISTOL", "Pistols"),
    ("PISTOLS", "Pistols"),
    ("HANDGUN", "Pistols"),
    ("HANDGUNS", "Pistols"),
    ("SIDEARM", "Sidearms"),
    ("SIDEARMS", "Sidearms"),
    ("SMG", "SMGs"),
    ("SMGS", "SMGs"),
    ("RIFLE", "Rifles"),
    ("RIFLES", "Rifles"),
    ("SHOTGUN", "Shotguns"),
    ("SHOTGUNS", "Shotguns"),
    ("SNIPER", "Sniper Rifles"),
    ("SNIPERS", "Sniper Rifles"),
    ("MG", "Machine Guns"),
    ("HEAVY", "Heavy"),
    ("LAUNCHER", "Heavy"),
    ("THROWN", "Throwables"),
    ("THROWABLE", "Throwables"),
    ("THROWABLES", "Throwables"),
    ("MELEE", "Melee"),
    ("UNARMED", "Unarmed"),
    ("TOOL", "Tools"),
    ("TOOLS", "Tools"),
    ("SPECIAL", "Special"),
];

fn known_weapon_category_label(hash: u32) -> Option<&'static str> {
    if hash == 0 {
        return None;
    }
    KNOWN_WEAPON_CATEGORIES.iter().find(|&&(k, _)| joaat(k) == hash).map(|&(_, v)| v)
}

fn title_case_identifier(raw: &str) -> String {
    raw.split('_')
        .filter(|p| !p.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str().to_ascii_lowercase()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn weather_name_from_hash(base: usize, hash: u32, index: u32) -> String {
    for &name in KNOWN_WEATHER_NAMES {
        if joaat(name) == hash {
            return title_case_identifier(name);
        }
    }
    if let Some(loc) = localized_string(base, hash) {
        return loc;
    }
    format!("Weather #{} ({hash:#010x})", index + 1)
}

/// Strips RAGE inline formatting tags like `~s~`, `~w~`, `~h~`, `~n~` and collapses whitespace.
fn clean_gxt_text(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '~' {
            // Skip until the matching `~` (max 16 chars so literal `~` isn't eaten).
            let look = chars.clone();
            let mut tag_len = 0usize;
            let mut closed = false;
            for tc in look {
                if tc == '~' {
                    closed = true;
                    break;
                }
                tag_len += 1;
                if tag_len > 16 {
                    break;
                }
            }
            if closed && tag_len > 0 {
                // `~n~` is a newline -> turn into space.
                let is_nl = tag_len == 1 && matches!(chars.peek(), Some('n' | 'N'));
                for _ in 0..=tag_len {
                    let _ = chars.next();
                }
                if is_nl {
                    out.push(' ');
                }
                continue;
            }
        }
        if c == '\r' || c == '\n' || c == '\t' {
            out.push(' ');
        } else {
            out.push(c);
        }
    }
    let collapsed: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() || collapsed.eq_ignore_ascii_case("NULL") {
        None
    } else {
        Some(collapsed)
    }
}

fn known_clothing_category_label(cat_hash: u32) -> Option<&'static str> {
    if cat_hash == 0 {
        return None;
    }
    KNOWN_CLOTHING_CATEGORIES
        .iter()
        .find_map(|&(key, label)| (joaat(key) == cat_hash).then_some(label))
}

/// Calls `TEXT_GetLocalizedStringByHash(hash, 0)` safely.
fn localized_string(base: usize, hash: u32) -> Option<String> {
    if hash == 0 {
        return None;
    }
    type GetText = unsafe extern "system" fn(u32, u32) -> usize;
    // SAFETY: verified at load; returns a C string pointer or null when second arg is 0.
    let ptr = unsafe { game::<GetText>(base, TEXT_GET_LOCALIZED)(hash, 0) };
    let raw = read_cstr(ptr, 160)?;
    clean_gxt_text(&raw)
}

/// The image the cheats act on (set at start; a test's fake one).
static BASE: AtomicUsize = AtomicUsize::new(0);
/// What [`verify`] found, once the image is there.
static ALLOWED: OnceLock<Vec<(Cheat, Result<(), String>)>> = OnceLock::new();

/// Rich cheat dispatch table keyed by u32 ticket (so `COPY_U32` closures work
/// for arbitrary 64-bit vehicle hashes, clothing hashes, etc.).
static NEXT_TICKET: AtomicU32 = AtomicU32::new(1);
static DISPATCH_SLOTS: Mutex<VecDeque<(u32, Cheat)>> = Mutex::new(VecDeque::new());

fn stash_cheat(cheat: Cheat) -> u32 {
    let mut ticket = NEXT_TICKET.fetch_add(1, Relaxed);
    if ticket == 0 || ticket == TICK_SENTINEL {
        ticket = NEXT_TICKET.fetch_add(2, Relaxed);
    }
    let mut slots = DISPATCH_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    if slots.len() >= 64 {
        slots.pop_front();
    }
    slots.push_back((ticket, cheat));
    ticket
}

fn take_stashed(ticket: u32) -> Option<Cheat> {
    let mut slots = DISPATCH_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let pos = slots.iter().position(|(id, _)| *id == ticket)?;
    slots.remove(pos).map(|(_, c)| c)
}

/// Persistent toggle & spawner state.
static GOD: AtomicBool = AtomicBool::new(false);
static NEVER_WANTED: AtomicBool = AtomicBool::new(false);
static VEH_GOD: AtomicBool = AtomicBool::new(false);
static INF_AMMO: AtomicBool = AtomicBool::new(false);
static INF_STAMINA: AtomicBool = AtomicBool::new(false);
static STAMINA_PEAK: AtomicU32 = AtomicU32::new(0);
static TICK_LAST: AtomicU64 = AtomicU64::new(0);
static GOD_REFILLS: AtomicU64 = AtomicU64::new(0);
static GOD_LOGGED: AtomicU64 = AtomicU64::new(0);
/// Entity ID of the last vehicle we spawned (for Warp / Delete).
static LAST_SPAWNED_VEH_ID: AtomicU32 = AtomicU32::new(0);
/// Catalog refresh state: tracks last discovered ped model hash & count.
static CATALOGS_LOADED: AtomicBool = AtomicBool::new(false);
static LAST_CATALOG_CHECK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PED_MODEL_HASH: AtomicU64 = AtomicU64::new(0);

fn any_ticking() -> bool {
    GOD.load(Relaxed)
        || NEVER_WANTED.load(Relaxed)
        || VEH_GOD.load(Relaxed)
        || INF_AMMO.load(Relaxed)
        || INF_STAMINA.load(Relaxed)
        || CUSTOM_GRAVITY_ACTIVE.load(Relaxed)
        || !CATALOGS_LOADED.load(Relaxed)
}

fn sync_ticking() {
    feed::set_cheat_ticking(any_ticking());
}

/// Publishes the live camera hook install status to the overlay feed.
pub(crate) fn sync_camera_hook_state() {
    feed::set_camera_hooked(victory_loader::camera_hook::hooked() == Some(Ok(())));
}

/// Starts the check of the image at `base`.
pub(crate) fn start(base: usize) {
    if base == 0 {
        return;
    }
    BASE.store(base, Relaxed);
    feed::set_cheat_thread_point(thread_point);
    sync_camera_hook_state();
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-title-cheats".into()).spawn(move || {
            std::thread::sleep(Duration::from_secs(1));
            sync_camera_hook_state();
            let allowed = verify(base);
            let bad: Vec<String> = allowed.iter().filter_map(|(c, a)| a.as_ref().err().map(|why| format!("{}: {why}", c.label()))).collect();
            if bad.is_empty() {
                tracing::info!("title cheats: all game functions verified (revamped Cheats tab ready)");
            } else {
                tracing::info!(not_offered = %bad.join(" | "), "title cheats: some are not offered");
            }
            feed::publish_cheats(allowed.clone());
            let _ = ALLOWED.set(allowed);
            // Enable ticking briefly so catalogs auto-populate once in world.
            sync_ticking();
        });
    });
}

fn thread_has_queues() -> bool {
    let tls: usize;
    // SAFETY: reads the TEB's TLS array pointer (gs:[0x58] on x64 Windows).
    unsafe { std::arch::asm!("mov {}, qword ptr gs:[0x58]", out(reg) tls, options(nostack, readonly, preserves_flags)) };
    let base = BASE.load(Relaxed);
    let fallback = peek(base + PHASE_FALLBACK + PHASE as usize * 4, 4).map(|v| v as u32 as i32);
    block_has_queues(tls, victory_loader::image_tls_index(), fallback)
}

fn block_has_queues(tls: usize, index: u32, fallback: Option<i32>) -> bool {
    let ready = || -> Option<bool> {
        let block = peek(tls + index as usize * 8, 8)? as usize;
        let initialised = peek(block + 8, 1)? != 0;
        let queues = peek(block + 0x1400, 8)? as usize;
        let mut queue = peek(queues + PHASE as usize * 8, 8)?;
        if queue == 0
            && let Some(other) = fallback.filter(|&f| (0..32).contains(&f))
        {
            queue = peek(queues + other as usize * 8, 8)?;
        }
        Some(initialised && queues != 0 && queue != 0)
    };
    tls != 0 && ready().unwrap_or(false)
}

fn thread_point() {
    point(false);
}

pub(crate) fn update_point() {
    static ON: OnceLock<bool> = OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_CHEATS_ON_UPDATE").is_none_or(|v| v != "0"))
        && (feed::cheats_pending() || any_ticking() || !feed::cheats_enabled())
    {
        point(true);
    }
}

pub(crate) fn queue_point(_phase: i32, _closure: usize) {
    if !feed::cheat_wants_thread() {
        return;
    }
    thread_local! {
        static INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if INSIDE.with(|i| i.replace(true)) {
        return;
    }
    let _ = std::panic::catch_unwind(|| point(false));
    INSIDE.with(|i| i.set(false));
}

fn say_queues(on_update: bool, has: bool) {
    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let thread = crate::title_settings::thread_id();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() >= 8 || seen.contains(&thread) {
        return;
    }
    seen.push(thread);
    tracing::info!(thread, on_update, has_queues = has, "title cheats: a thread of the game's called in with a cheat waiting");
}

fn millis_since_start() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
}

fn tick_due() -> bool {
    millis_since_start().saturating_sub(TICK_LAST.load(Relaxed)) >= TICK_EVERY.as_millis() as u64
}

fn is_allowed(allowed: &[(Cheat, Result<(), String>)], cheat: Cheat) -> Result<(), String> {
    allowed
        .iter()
        .find(|a| a.0 == cheat.kind())
        .map(|a| a.1.clone())
        .unwrap_or_else(|| Err("Unknown cheat.".to_owned()))
}

fn point(on_update: bool) {
    if !feed::cheats_enabled() {
        feed::drop_cheat_requests("Not made: the Cheats tab was turned off.");
        let mut turned_off = false;
        if GOD.swap(false, Relaxed) {
            feed::set_god_mode(false);
            feed::cheat_outcome(Cheat::GodMode(false), Outcome::Applied, "Off: the Cheats tab was turned off.".to_owned());
            turned_off = true;
        }
        if NEVER_WANTED.swap(false, Relaxed) {
            feed::set_never_wanted(false);
            turned_off = true;
        }
        if VEH_GOD.swap(false, Relaxed) {
            feed::set_vehicle_god_mode(false);
            turned_off = true;
        }
        if INF_AMMO.swap(false, Relaxed) {
            feed::set_infinite_ammo(false);
            let base = BASE.load(Relaxed);
            if base != 0
                && let Some(ped) = peek(base + PLAYER_PED, 8)
                && ped != 0
            {
                let _ = set_ped_infinite_ammo(base, ped as usize, false);
            }
            turned_off = true;
        }
        if INF_STAMINA.swap(false, Relaxed) {
            feed::set_infinite_stamina(false);
            turned_off = true;
        }
        if CUSTOM_GRAVITY_ACTIVE.swap(false, Relaxed) {
            let base = BASE.load(Relaxed);
            if base != 0 {
                let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
                let _ = set_gravity(base, ped, (-9.8f32).to_bits());
            }
            turned_off = true;
        }
        if feed::freecam_enabled() {
            feed::set_freecam_enabled(false);
            let base = BASE.load(Relaxed);
            if base != 0 {
                unfreeze_player_if_needed(base);
            }
        }
        if feed::camera_fov_override() > 0.0 {
            feed::set_camera_fov_override(0.0);
        }
        if turned_off {
            sync_ticking();
        }
        return;
    }
    let base = BASE.load(Relaxed);
    let Some(allowed) = ALLOWED.get() else { return };
    if base == 0 {
        return;
    }
    let want_tick = any_ticking() && tick_due();
    if !feed::cheats_pending() && !want_tick {
        return;
    }
    let has_queues = thread_has_queues();
    if feed::cheats_pending() {
        say_queues(on_update, has_queues);
    }
    if !has_queues && !on_update {
        static SAID: AtomicBool = AtomicBool::new(false);
        if feed::cheat_request_age().is_some_and(|age| age > Duration::from_secs(5)) && !SAID.swap(true, Relaxed) {
            tracing::info!("title cheats: a cheat waits; the game's calls into ours so far came from threads without its task queues");
        }
        return;
    }
    let hand = |ticket: u32| {
        if has_queues {
            hand_to_game(base, ticket);
        } else {
            run(&ticket);
        }
    };
    while let Some(cheat) = feed::take_cheat_request() {
        match is_allowed(allowed, cheat) {
            Ok(()) if has_queues => queue(base, cheat),
            Ok(()) => {
                tracing::info!(
                    cheat = cheat.label(),
                    thread = crate::title_settings::thread_id(),
                    "title cheats: made at once on the game's update thread (it has no task queues)"
                );
                let ticket = stash_cheat(cheat);
                run(&ticket);
            }
            Err(why) => feed::cheat_outcome(cheat, Outcome::Refused, why),
        }
    }
    if want_tick {
        TICK_LAST.store(millis_since_start(), Relaxed);
        hand(TICK_SENTINEL);
    }
}

/// A closure as the game's task queue / async callbacks take it.
#[repr(C)]
struct Closure {
    data: *const u8,
    invoke: usize,
    manage: usize,
    finish: usize,
}

fn queue(base: usize, cheat: Cheat) {
    tracing::info!(cheat = cheat.label(), thread = crate::title_settings::thread_id(), "title cheats: handed to the game's task queue");
    feed::cheat_outcome(cheat, Outcome::Waiting, "Handed to the game's update; waiting for it to run.".to_owned());
    let ticket = stash_cheat(cheat);
    hand_to_game(base, ticket);
}

fn hand_to_game(base: usize, ticket: u32) {
    let closure = Closure {
        data: (&ticket as *const u32).cast(),
        invoke: run as *const () as usize,
        manage: base + COPY_U32,
        finish: base + NOTHING,
    };
    type RunInPhase = unsafe extern "system" fn(i32, *const Closure);
    // SAFETY: verified at load; copies the 4-byte capture before returning.
    unsafe {
        game::<RunInPhase>(base, RUN_IN_PHASE)(PHASE, &closure);
    }
}

extern "system" fn run(ticket: *const u32) {
    // SAFETY: the capture the queue copied from ours.
    let ticket = unsafe { ticket.read() };
    let base = BASE.load(Relaxed);
    if ticket == TICK_SENTINEL {
        let _ = std::panic::catch_unwind(|| periodic_tick(base));
        return;
    }
    let Some(cheat) = take_stashed(ticket) else { return };
    let done = std::panic::catch_unwind(|| apply(base, cheat)).unwrap_or_else(|_| Err("a panic in our code".to_owned()));
    match done {
        Ok(text) => {
            tracing::info!(cheat = cheat.label(), what = %text, "title cheats: made by the game");
            feed::cheat_outcome(cheat, Outcome::Applied, text);
        }
        Err(why) => {
            tracing::info!(cheat = cheat.label(), why = %why, "title cheats: not made");
            feed::cheat_outcome(cheat, Outcome::Refused, why);
        }
    }
}

type Entity = unsafe extern "system" fn(usize);
type EntityToComponent = unsafe extern "system" fn(u32) -> usize;

unsafe fn game<T: Copy>(base: usize, at: usize) -> T {
    // SAFETY: by the caller; `T` is a function pointer type.
    unsafe { std::mem::transmute_copy::<usize, T>(&(base + at)) }
}

fn wanted_level(base: usize, ped: usize) -> Option<i32> {
    let id = peek(ped + ENTITY_ID, 4)? as u32;
    let component = unsafe { game::<EntityToComponent>(base, WANTED_OF)(id) };
    (component != 0).then(|| peek(component + WANTED_LEVEL, 4).map(|v| v as i32)).flatten()
}

fn health(base: usize, ped: usize) -> Option<(f32, f32)> {
    type HealthOf = unsafe extern "system" fn(usize, u8) -> usize;
    let component = unsafe { game::<HealthOf>(base, HEALTH_OF)(ped, 0) };
    if component == 0 {
        return None;
    }
    let f = |at: usize| peek(component + at, 4).map(|v| f32::from_bits(v as u32));
    Some((f(0x40)?, f(0x38)?))
}

fn repair_vehicle_ptr(base: usize, vehicle: usize) -> Result<usize, String> {
    unsafe { game::<Entity>(base, REPAIR_VEHICLE)(vehicle) };
    let id = peek(vehicle + ENTITY_ID, 4).ok_or("the vehicle cannot be read")? as u32;
    let parts = unsafe { game::<EntityToComponent>(base, VEHICLE_PARTS)(id) };
    let count = if parts == 0 { 0 } else { peek(parts + 0xc4, 4).unwrap_or(0) as usize };
    let list = if count == 0 { 0 } else { peek(parts + 0xc8, 8).unwrap_or(0) as usize };
    if list != 0 {
        for i in 0..count {
            unsafe { game::<Entity>(base, REPAIR_PART)(list + i * 0x14) };
        }
    }
    Ok(if list != 0 { count } else { 0 })
}

fn apply(base: usize, cheat: Cheat) -> Result<String, String> {
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    let needs_ped = !matches!(
        cheat,
        Cheat::NextWeather
            | Cheat::SetWeather { .. }
            | Cheat::SetHour(_)
            | Cheat::SetTime { .. }
            | Cheat::FreezeTime(_)
            | Cheat::SetTimeScale(_)
            | Cheat::SetGravity(_)
            | Cheat::RevealMap(_)
            | Cheat::FreeCam(_)
            | Cheat::RefreshTunables
            | Cheat::ApplyTunableEdit
            | Cheat::GodMode(false)
            | Cheat::NeverWanted(false)
            | Cheat::VehicleGodMode(false)
            | Cheat::InfiniteAmmo(false)
            | Cheat::InfiniteStamina(false)
            | Cheat::RefreshCatalogs
    );
    if ped == 0 && needs_ped {
        return Err("No player in the world yet (the game's player pointer is empty).".to_owned());
    }
    match cheat {
        Cheat::Heal => {
            let id = peek(ped + ENTITY_ID, 4).ok_or("the player cannot be read")? as u32;
            type Guard = unsafe extern "system" fn(u32) -> u8;
            if unsafe { game::<Guard>(base, HEAL_GUARD)(id) } & 1 != 0 {
                return Err("The game does not heal the player now (dead, or a state it keeps).".to_owned());
            }
            let before = health(base, ped);
            unsafe { game::<Entity>(base, REFILL_HEALTH)(ped) };
            Ok(match (before, health(base, ped)) {
                (Some((was, _)), Some((now, most))) => format!("Health {was:.0} -> {now:.0} (max {most:.0})."),
                _ => "Refilled health.".to_owned(),
            })
        }
        Cheat::ClearWanted => {
            let before = wanted_level(base, ped);
            type SetWanted = unsafe extern "system" fn(usize, i32, u8, u8, u8);
            unsafe { game::<SetWanted>(base, SET_WANTED)(ped, 0, 1, 1, 1) };
            match (before, wanted_level(base, ped)) {
                (Some(was), Some(0)) => Ok(format!("Wanted level {was} -> 0.")),
                (_, Some(now)) => Err(format!("Wanted level {now} (clearing).")),
                _ => Ok("Cleared wanted level.".to_owned()),
            }
        }
        Cheat::WantedUp | Cheat::WantedDown => {
            let before = wanted_level(base, ped);
            let at = if cheat == Cheat::WantedUp { WANTED_UP } else { WANTED_DOWN };
            unsafe { game::<Entity>(base, at)(ped) };
            match (before, wanted_level(base, ped)) {
                (Some(was), Some(now)) if was != now => Ok(format!("Wanted level {was} -> {now}.")),
                (Some(was), Some(_)) => Err(format!("Wanted level stays {was}.")),
                _ => Ok("Updated wanted level.".to_owned()),
            }
        }
        Cheat::NeverWanted(on) => {
            NEVER_WANTED.store(on, Relaxed);
            feed::set_never_wanted(on);
            sync_ticking();
            if on && ped != 0 {
                type SetWanted = unsafe extern "system" fn(usize, i32, u8, u8, u8);
                unsafe { game::<SetWanted>(base, SET_WANTED)(ped, 0, 1, 1, 1) };
            }
            Ok(if on { "Never wanted enabled.".to_owned() } else { "Never wanted disabled.".to_owned() })
        }
        Cheat::RepairVehicle => {
            let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
            if vehicle == 0 {
                return Err("No current vehicle.".to_owned());
            }
            let parts = repair_vehicle_ptr(base, vehicle)?;
            Ok(format!("Repaired vehicle ({parts} parts)."))
        }
        Cheat::VehicleGodMode(on) => {
            VEH_GOD.store(on, Relaxed);
            feed::set_vehicle_god_mode(on);
            sync_ticking();
            if on {
                let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
                if vehicle != 0 {
                    let _ = repair_vehicle_ptr(base, vehicle);
                }
            }
            Ok(if on { "Vehicle god mode enabled.".to_owned() } else { "Vehicle god mode disabled.".to_owned() })
        }
        Cheat::FlipVehicle => flip_vehicle(base),
        Cheat::DeleteVehicle => delete_vehicle(base),
        Cheat::WarpIntoLastVehicle => warp_into_last_vehicle(base, ped),
        Cheat::NextWeather => {
            let types = || Some((peek(base + WEATHER_FROM, 4)? as u32, peek(base + WEATHER_TO, 4)? as u32));
            let before = types();
            type Step = unsafe extern "system" fn();
            unsafe { game::<Step>(base, NEXT_WEATHER)() };
            refresh_weather_catalog(base);
            Ok(match (before, types()) {
                (Some(was), Some(now)) => format!("Weather {}/{} -> {}/{}.", was.0, was.1, now.0, now.1),
                _ => "Cycled to next weather.".to_owned(),
            })
        }
        Cheat::SetWeather { index, lock } => set_weather_immediate(base, index, lock),
        Cheat::SetHour(hour) => set_clock_time(base, hour, 0, true),
        Cheat::SetTime { hour, minute } => set_clock_time(base, hour, minute, false),
        Cheat::FreezeTime(on) => freeze_time(base, on),
        Cheat::SpawnVehicle { hash, warp_in } => spawn_vehicle_by_hash(base, ped, hash, warp_in),
        Cheat::GiveWeapon { hash, equip } => give_weapon(base, ped, hash, equip),
        Cheat::AddCash => add_cash(base),
        Cheat::GodMode(on) => {
            GOD.store(on, Relaxed);
            feed::set_god_mode(on);
            sync_ticking();
            if !on {
                return Ok(format!("God mode off ({} refills while on).", GOD_REFILLS.load(Relaxed)));
            }
            GOD_REFILLS.store(0, Relaxed);
            Ok(match health(base, ped) {
                Some((now, most)) => format!("God mode on ({now:.0}/{most:.0} HP)."),
                None => "God mode on.".to_owned(),
            })
        }
        Cheat::InfiniteAmmo(on) => {
            INF_AMMO.store(on, Relaxed);
            feed::set_infinite_ammo(on);
            sync_ticking();
            let native_set = if ped != 0 { set_ped_infinite_ammo(base, ped, on) } else { false };
            if !on {
                tracing::info!(native_cleared = native_set, "title cheats: infinite ammo disabled");
                return Ok("Infinite ammo disabled.".to_owned());
            }
            let filled = refill_ammo_once(base, ped);
            tracing::info!(native_set, filled, "title cheats: infinite ammo enabled");
            Ok(if native_set && filled {
                "Infinite ammo & bottomless clip enabled (active weapon topped off).".to_owned()
            } else if native_set {
                "Infinite ammo & bottomless clip enabled.".to_owned()
            } else if filled {
                "Infinite ammo enabled (active weapon topped off).".to_owned()
            } else {
                "Infinite ammo enabled (waiting for player weapon manager).".to_owned()
            })
        }
        Cheat::InfiniteStamina(on) => {
            INF_STAMINA.store(on, Relaxed);
            feed::set_infinite_stamina(on);
            sync_ticking();
            if !on {
                return Ok("Infinite stamina disabled.".to_owned());
            }
            match refill_stamina_once(base, ped) {
                Some((_, target)) => Ok(format!("Infinite stamina enabled (pinned at {target:.0}).")),
                None => Ok("Infinite stamina enabled (waiting for ped motion task).".to_owned()),
            }
        }
        Cheat::TeleportWaypoint => teleport_to_waypoint(base, ped),
        Cheat::SetTimeScale(bits) => set_time_scale(base, bits),
        Cheat::SetGravity(bits) => set_gravity(base, ped, bits),
        Cheat::RevealMap(on) => reveal_map(base, on),
        Cheat::FreeCam(on) => toggle_freecam(base, on),
        Cheat::TeleportToFreeCam => teleport_to_freecam(base, ped),
        Cheat::RefreshTunables => scan_tunables(base),
        Cheat::ApplyTunableEdit => apply_tunable_edits(base),
        Cheat::EquipClothing { hash, is_outfit } => equip_clothing(base, ped, hash, is_outfit),
        Cheat::RemoveClothing { hash, is_outfit } => remove_clothing(base, ped, hash, is_outfit),
        Cheat::RefreshCatalogs => Ok(refresh_all_catalogs(base, true)),
    }
}

fn periodic_tick(base: usize) {
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    // Auto-populate live catalogs once the world / player is loaded (and refresh
    // wardrobe automatically if the player switches between Jason & Lucia!).
    let now_ms = millis_since_start();
    let ped_model = if ped != 0 {
        peek(ped + 0x20, 8)
            .filter(|&mi| mi != 0)
            .and_then(|mi| peek(mi as usize + 0x60, 8))
            .unwrap_or(0)
    } else {
        0
    };
    let switched_char = ped_model != 0 && ped_model != LAST_PED_MODEL_HASH.load(Relaxed);
    if (!CATALOGS_LOADED.load(Relaxed) || switched_char)
        && now_ms.saturating_sub(LAST_CATALOG_CHECK_MS.load(Relaxed)) >= 1500
    {
        LAST_CATALOG_CHECK_MS.store(now_ms, Relaxed);
        if let Some(allowed) = ALLOWED.get()
            && is_allowed(allowed, Cheat::RefreshCatalogs).is_ok()
        {
            let _ = refresh_all_catalogs(base, false);
        }
    }

    if GOD.load(Relaxed) && ped != 0
        && let Some(id) = peek(ped + ENTITY_ID, 4)
    {
        type Guard = unsafe extern "system" fn(u32) -> u8;
        if unsafe { game::<Guard>(base, HEAL_GUARD)(id as u32) } & 1 == 0
            && let Some((was, most)) = health(base, ped)
            && was < most
        {
            unsafe { game::<Entity>(base, REFILL_HEALTH)(ped) };
            let n = GOD_REFILLS.fetch_add(1, Relaxed) + 1;
            let now = health(base, ped).map_or(f32::NAN, |h| h.0);
            if now_ms.saturating_sub(GOD_LOGGED.load(Relaxed)) >= 10_000 {
                GOD_LOGGED.store(now_ms, Relaxed);
                tracing::info!(refills = n, was, now, most, "title cheats: god mode refilled health");
            }
            feed::cheat_outcome(Cheat::GodMode(true), Outcome::Applied, format!("God mode on ({n} refills, {now:.0}/{most:.0} HP)."));
        }
    }

    if NEVER_WANTED.load(Relaxed) && ped != 0 && wanted_level(base, ped).is_some_and(|w| w > 0) {
        type SetWanted = unsafe extern "system" fn(usize, i32, u8, u8, u8);
        unsafe { game::<SetWanted>(base, SET_WANTED)(ped, 0, 1, 1, 1) };
    }

    if VEH_GOD.load(Relaxed) {
        let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
        if vehicle != 0 {
            let _ = repair_vehicle_ptr(base, vehicle);
        }
    }

    if INF_AMMO.load(Relaxed) && ped != 0 {
        let _ = set_ped_infinite_ammo(base, ped, true);
        let _ = refill_ammo_once(base, ped);
    }

    if INF_STAMINA.load(Relaxed) && ped != 0 {
        let _ = refill_stamina_once(base, ped);
    }

    if CUSTOM_GRAVITY_ACTIVE.load(Relaxed) && ped != 0 {
        let gz = f32::from_bits(CUSTOM_GRAVITY_GZ.load(Relaxed));
        let _ = apply_ped_jump_height_scale(base, ped, gz);
    }
}

// ---------------------------------------------------------------------------
// Weather & Clock
// ---------------------------------------------------------------------------

fn set_weather_immediate(base: usize, index: u32, lock: bool) -> Result<String, String> {
    let count = peek(base + WEATHER_COUNT, 4).unwrap_or(0) as u32;
    if count == 0 || index >= count {
        return Err(format!("Weather index {index} out of range (table has {count} entries)."));
    }
    type SetImmediate = unsafe extern "system" fn(u32, u32);
    // SAFETY: verified at load; flags bit 0 = lock weather.
    unsafe { game::<SetImmediate>(base, WEATHER_SET_IMMEDIATE)(index, u32::from(lock)) };
    refresh_weather_catalog(base);
    let label = feed::weathers()
        .entries
        .iter()
        .find(|e| e.index == index)
        .map(|e| e.name.clone())
        .unwrap_or_else(|| format!("Weather #{index}"));
    Ok(format!("Weather set to {label}{}.", if lock { " (locked)" } else { "" }))
}

fn set_clock_time(base: usize, hour: u8, minute: u8, advance_day: bool) -> Result<String, String> {
    let h = u32::from(hour % 24);
    let m = u32::from(minute % 60);
    let clock = || Some((peek(base + CLOCK_TIME, 4)? as u32, peek(base + CLOCK_TIME + 4, 4)? as u32));
    let before = clock();
    type SetClock = unsafe extern "system" fn(u32, u32, u32);
    let target = if advance_day { ADVANCE_CLOCK } else { SET_CLOCK_EXACT };
    unsafe { game::<SetClock>(base, target)(h, m, 0) };
    match (before, clock()) {
        (Some(was), Some(now)) => Ok(format!("Clock {:02}:{:02} -> {:02}:{:02}.", was.0, was.1, now.0, now.1)),
        _ => Ok(format!("Clock set to {:02}:{:02}.", h, m)),
    }
}

fn freeze_time(base: usize, on: bool) -> Result<String, String> {
    // SAFETY: verified `CLOCK_UPDATE` checks `g_bClockPaused` at `base + CLOCK_PAUSED` (1 byte).
    let ptr = (base + CLOCK_PAUSED) as *mut u8;
    if peek(base + CLOCK_PAUSED, 1).is_none() {
        return Err("Clock pause byte is not readable.".to_owned());
    }
    unsafe { std::ptr::write_volatile(ptr, u8::from(on)) };
    feed::set_freeze_time(on);
    Ok(if on { "Time frozen.".to_owned() } else { "Time resumed.".to_owned() })
}

// ---------------------------------------------------------------------------
// Time Scale, World Gravity, Infinite Ammo, Infinite Stamina & Waypoint TP
// ---------------------------------------------------------------------------

fn set_time_scale(base: usize, scale_bits: u32) -> Result<String, String> {
    let raw = f32::from_bits(scale_bits);
    if !raw.is_finite() {
        return Err("Time scale must be a finite number.".to_owned());
    }
    let scale = raw.clamp(0.1, 3.0);
    if peek(base + TIME_SCALE_MODE, 4).is_none() {
        return Err("Time scale mode global is not readable.".to_owned());
    }
    // `FUN_143e957b0` reduces 7 slots using MIN when mode == 0 (clamping >1.0 back
    // to 1.0) and MAX when mode == 1. Switch mode automatically for fast-forward.
    let mode: u32 = if scale > 1.0 { 1 } else { 0 };
    unsafe { std::ptr::write_volatile((base + TIME_SCALE_MODE) as *mut u32, mode) };

    type SetScale = unsafe extern "system" fn(f32);
    // SAFETY: verified at load (`TIME_SET_SCALE` = `FUN_143e957b0`, f32 in xmm0).
    unsafe { game::<SetScale>(base, TIME_SET_SCALE)(scale) };

    let effective = peek(base + TIME_SCALE_EFFECTIVE, 4)
        .map(|v| f32::from_bits(v as u32))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(scale);
    feed::set_time_scale(effective);
    Ok(format!("Time scale set to {effective:.2}x."))
}

/// Saved original ped jump trajectory gravity floats (`DAT_149aa3130` & `DAT_149aa3134`)
/// so restoring Normal (`-9.8`) restores the exact game-loaded values.
static ORIG_PED_JUMP_GRAVITY: OnceLock<(f32, f32)> = OnceLock::new();
/// Saved original player ped jump target heights (`*(jump_cfg + 0x00 / +0x04)`).
static ORIG_PED_JUMP_HEIGHTS: OnceLock<(f32, f32)> = OnceLock::new();
/// Whether a non-default world gravity preset is active (keeps ped jump height scaling synced).
static CUSTOM_GRAVITY_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Active world Z-gravity (`f32::to_bits`, default `-9.8`).
static CUSTOM_GRAVITY_GZ: AtomicU32 = AtomicU32::new(0xc11c_cccd); // -9.8f32

/// Computes the target-height multiplier for `FUN_142fe3310` (`v_z = sqrt(2 * mag * h)`)
/// so low / Moon / Zero-G gravity preserves full normal jump launch speed instead of
/// shrinking `v_z` down to a tiny hop.
fn gravity_jump_height_scale(gz: f32) -> f32 {
    if (gz - (-9.8)).abs() < 0.05 || gz < -9.8 {
        1.0
    } else if gz.abs() < 0.05 {
        // Zero-G (`DAT_146dd5d7c` nudged to 0.05): `sqrt(2 * 0.05 * 120 * h)` preserves ~normal launch speed.
        120.0
    } else if gz < 0.0 {
        // Low / Moon gravity: scale height inversely with |gz| so launch speed stays normal and apex rises 9.8/|gz|x.
        (9.8 / gz.abs()).clamp(1.0, 20.0)
    } else {
        // Inverted (+Z) gravity: strong upward jump launch to break ground-snap into upward flight.
        8.0
    }
}

/// Scales the player ped's jump target heights (`FUN_141fede30(ped_id) + 0x00 / +0x04`)
/// to compensate for `FUN_142fe3310` scaling jump launch velocity by `sqrt(DAT_146dd5d7c)`.
fn apply_ped_jump_height_scale(base: usize, ped: usize, gz: f32) -> Option<(f32, f32)> {
    if ped == 0 {
        return None;
    }
    let id = peek(ped + ENTITY_ID, 4)? as u32;
    // SAFETY: verified at load (`PED_JUMP_CONFIG` = `FUN_141fede30`).
    let cfg = unsafe { game::<EntityToComponent>(base, PED_JUMP_CONFIG)(id) };
    if cfg == 0 {
        return None;
    }
    let cur_h0 = peek(cfg, 4).map(|v| f32::from_bits(v as u32))?;
    let cur_h1 = peek(cfg + 4, 4).map(|v| f32::from_bits(v as u32))?;
    let &(orig_h0, orig_h1) = match ORIG_PED_JUMP_HEIGHTS.get() {
        Some(v) => v,
        None => {
            if !cur_h0.is_finite() || !cur_h1.is_finite() || !(0.05..=5.0).contains(&cur_h0) || !(0.05..=5.0).contains(&cur_h1) {
                return None;
            }
            ORIG_PED_JUMP_HEIGHTS.get_or_init(|| (cur_h0, cur_h1))
        }
    };
    let scale = gravity_jump_height_scale(gz);
    let next_h0 = orig_h0 * scale;
    let next_h1 = orig_h1 * scale;
    if (cur_h0 - next_h0).abs() > 1e-3 || (cur_h1 - next_h1).abs() > 1e-3 {
        // SAFETY: `cfg` is the live ped jump config at `ECS_GetComponentSlot33 + 0xcc0` verified in `FUN_142fe3310`.
        unsafe {
            std::ptr::write_volatile(cfg as *mut f32, next_h0);
            std::ptr::write_volatile((cfg + 4) as *mut f32, next_h1);
        }
    }
    Some((next_h0, next_h1))
}

fn set_gravity(base: usize, ped: usize, gz_bits: u32) -> Result<String, String> {
    let raw = f32::from_bits(gz_bits);
    if !raw.is_finite() {
        return Err("Gravity must be a finite number.".to_owned());
    }
    let gz = raw.clamp(-50.0, 50.0);

    #[repr(C, align(16))]
    struct Vec4([f32; 4]);
    let gravity_vec = Vec4([0.0, 0.0, gz, 0.0]);

    type SetGravity = unsafe extern "system" fn(*const Vec4);
    // SAFETY: verified at load (`PHYSICS_SET_GRAVITY` = `FUN_1459b2640`); updates
    // magnitude, unit vector, phSimulator::sm_Gravity, active entities, and cloth/jump thresholds.
    unsafe { game::<SetGravity>(base, PHYSICS_SET_GRAVITY)(&gravity_vec) };

    // In Zero-G (`0.0`), `FUN_142fe3310` skips the jump launch impulse when
    // `-DAT_146dd5d7c * scale >= 0.0`. Keep `phSimulator::sm_Gravity` at true `0.0`
    // for all rigid bodies/vehicles/ragdolls while nudging the positive magnitude
    // global to `0.05` (with compensated jump height in `apply_ped_jump_height_scale`)
    // so on-foot jumps launch at full normal speed into weightless Zero-G float.
    if gz.abs() < 0.05 {
        // SAFETY: `DAT_146dd5d7c` is verified by `PHYSICS_SET_GRAVITY` (`FUN_1459b2640`).
        unsafe { std::ptr::write_volatile((base + PHYSICS_GRAVITY_MAG) as *mut f32, 0.05) };
    }

    // Also update the ped jump/climb/vault trajectory gravity globals read by
    // `FUN_1442e7440` & `FUN_141a3bd90` (`CTaskJump::ProcessPhysics` -> `FUN_142fe7a70`),
    // which otherwise stay at `-9.8 m/s²` and override on-foot jump arcs.
    let mut ped_jump_applied: Option<f32> = None;
    let ready = peek(base + PED_JUMP_GRAVITY_READY, 1).unwrap_or(0) == 1;
    let cur_g0 = peek(base + PED_JUMP_GRAVITY_0, 4).map(|v| f32::from_bits(v as u32));
    let cur_g1 = peek(base + PED_JUMP_GRAVITY_1, 4).map(|v| f32::from_bits(v as u32));
    if let (Some(g0), Some(g1)) = (cur_g0, cur_g1)
        && (ORIG_PED_JUMP_GRAVITY.get().is_some()
            || ready
            || (g0.is_finite() && g0 != 0.0 && (-50.0..=50.0).contains(&g0)))
    {
        let &(orig_g0, orig_g1) = ORIG_PED_JUMP_GRAVITY.get_or_init(|| {
            (
                if g0.is_finite() && g0 != 0.0 { g0 } else { -9.8 },
                if g1.is_finite() && g1 != 0.0 { g1 } else { -9.8 },
            )
        });
        let (next_g0, next_g1) = if (gz - (-9.8)).abs() < 0.05 {
            (orig_g0, orig_g1)
        } else if gz.abs() < 0.05 {
            // Near-zero without triggering `ABS(g) < 1e-6` guard in `FUN_1442e7310`.
            (-0.05, -0.05)
        } else {
            (gz, gz)
        };
        // SAFETY: `DAT_149aa3130` & `DAT_149aa3134` are verified by `PED_JUMP_GRAVITY_GET` (`FUN_1442e7440`).
        unsafe {
            std::ptr::write_volatile((base + PED_JUMP_GRAVITY_0) as *mut f32, next_g0);
            std::ptr::write_volatile((base + PED_JUMP_GRAVITY_1) as *mut f32, next_g1);
        }
        ped_jump_applied = Some(next_g0);
    }

    let jump_heights = apply_ped_jump_height_scale(base, ped, gz);
    let non_default = (gz - (-9.8)).abs() >= 0.05;
    CUSTOM_GRAVITY_GZ.store(gz.to_bits(), Relaxed);
    CUSTOM_GRAVITY_ACTIVE.store(non_default, Relaxed);
    sync_ticking();

    let sim_gz = peek(base + PHYSICS_SIM_GRAVITY + 8, 4).map(|v| f32::from_bits(v as u32));
    let mag = peek(base + PHYSICS_GRAVITY_MAG, 4).map(|v| f32::from_bits(v as u32));
    tracing::info!(gz, ?sim_gz, ?mag, ?ped_jump_applied, ?jump_heights, "title cheats: world + ped jump gravity applied");

    feed::set_gravity(gz);
    Ok(format!("World gravity set to {gz:+.2} m/s² (Z)."))
}

/// Decodes `CPedInventory`'s obfuscated `m_bInfiniteAmmo` boolean (`FUN_1414f2070`),
/// stored as `(val @ +0x2bc, key @ +0x2bd)` (`CPedWeaponManager + 0x44c/+0x44d`).
fn decode_obfuscated_inf_ammo(key: u8, val: u8) -> bool {
    let c = key.rotate_left(1);
    let shift = u32::from((c & 3) + 5);
    let b = (val ^ c).rotate_left(4).rotate_left(shift);
    ((!b) & 1) != 0
}

/// Encodes `on` into the exact byte format expected by `FUN_1414f2070` (using
/// `target_b = 0x00` for `true` so `test bl, 1` is zero, and `0xff` for `false`
/// matching `FUN_141aac780`).
fn encode_obfuscated_inf_ammo(key: u8, on: bool) -> u8 {
    let c = key.rotate_left(1);
    let shift = u32::from((c & 3) + 5);
    let target_b = if on { 0x00u8 } else { 0xffu8 };
    target_b.rotate_right(shift).rotate_right(4) ^ c
}

/// Sets or clears the title's native `CPedWeaponManager` infinite-clip flag
/// (`+0x44e` bit 0, read by `FUN_1412e22f0` inside `FUN_140dfa9c0`) and
/// `CPedInventory` infinite-ammo flag (`+0x44c/+0x44d`, read by `FUN_1414f2070`).
fn set_ped_infinite_ammo(base: usize, ped: usize, on: bool) -> bool {
    let Some(id) = peek(ped + ENTITY_ID, 4) else {
        return false;
    };
    // SAFETY: verified at load (`PED_WEAPON_MGR` = `FUN_1450ab0d0`).
    let mgr = unsafe { game::<EntityToComponent>(base, PED_WEAPON_MGR)(id as u32) };
    if mgr == 0 {
        return false;
    }
    let Some(clip_byte) = peek(mgr + 0x44e, 1).map(|v| v as u8) else {
        return false;
    };
    let Some(ammo_val) = peek(mgr + 0x44c, 1).map(|v| v as u8) else {
        return false;
    };
    let Some(ammo_key) = peek(mgr + 0x44d, 1).map(|v| v as u8) else {
        return false;
    };

    let want_clip = if on { clip_byte | 1 } else { clip_byte & !1 };
    if want_clip != clip_byte {
        // SAFETY: `mgr` is the live `CPedWeaponManager` returned by `FUN_1450ab0d0`;
        // bit 0 at `+0x44e` is `m_bInfiniteAmmoClip` (verified in `FUN_1412e22f0` and `FUN_141aac780`).
        unsafe { std::ptr::write_volatile((mgr + 0x44e) as *mut u8, want_clip) };
    }

    if decode_obfuscated_inf_ammo(ammo_key, ammo_val) != on {
        let encoded = encode_obfuscated_inf_ammo(ammo_key, on);
        // SAFETY: `mgr + 0x44c` is `CPedInventory + 0x2bc` (`m_bInfiniteAmmo`, verified in `FUN_1414f2070`).
        unsafe { std::ptr::write_volatile((mgr + 0x44c) as *mut u8, encoded) };
    }
    true
}

fn refill_weapon_ptr(base: usize, weapon: usize) -> bool {
    if weapon == 0 {
        return false;
    }
    let Some(flags) = peek(weapon + 0x11cb, 1) else { return false };
    if flags & 2 != 0 {
        // Magazine-fed firearm (`CWeapon` clip + reserve slot array at +0x328, stride 0x14).
        let Some(clip_size_raw) = peek(weapon + 0x11a0, 4) else { return false };
        let clip_size = clip_size_raw as u32 as i32;
        if clip_size <= 0 || clip_size > 10_000 {
            return false;
        }
        let Some(slot_count) = peek(weapon + 0x330, 2) else { return false };
        let Some(slot_idx) = peek(weapon + 0x338, 4) else { return false };
        let Some(slots_ptr) = peek(weapon + 0x328, 8) else { return false };
        let slots_ptr = slots_ptr as usize;
        if slots_ptr == 0 || (slot_idx as u32) >= (slot_count as u32) {
            return false;
        }
        let slot = slots_ptr + (slot_idx as u32 as usize) * 0x14;
        let Some(cur_clip) = peek(slot + 0x0c, 4).map(|v| v as u32 as i32) else { return false };
        let Some(cur_total) = peek(slot + 0x10, 4).map(|v| v as u32 as i32) else { return false };

        let mut changed = false;
        let min_reserve = clip_size.saturating_mul(4).max(clip_size);
        if cur_total < min_reserve {
            unsafe { std::ptr::write_volatile((slot + 0x10) as *mut i32, min_reserve) };
            changed = true;
        }
        if cur_clip < clip_size {
            type SetClip = unsafe extern "system" fn(usize, i32, u32);
            // SAFETY: verified at load (`WEAPON_SET_AMMO_IN_CLIP` = `FUN_140dfa360`);
            // clamps to clip size, syncs inventory delta, and clears empty-clip state.
            unsafe { game::<SetClip>(base, WEAPON_SET_AMMO_IN_CLIP)(weapon, clip_size, u32::MAX) };
            changed = true;
        }
        changed
    } else {
        // Non-clip weapon (throwables, rockets, single-count items at +0x31a).
        let Some(cur) = peek(weapon + 0x31a, 2).map(|v| v as u16 as i16) else { return false };
        if (0..10).contains(&cur) {
            unsafe { std::ptr::write_volatile((weapon + 0x31a) as *mut i16, 25) };
            true
        } else {
            false
        }
    }
}

fn refill_ammo_once(base: usize, ped: usize) -> bool {
    type GetEquipped = unsafe extern "system" fn(usize) -> usize;
    // SAFETY: verified at load (`PED_GET_EQUIPPED_WEAPON` = `FUN_140b19180`).
    let weapon_obj = unsafe { game::<GetEquipped>(base, PED_GET_EQUIPPED_WEAPON)(ped) };
    if weapon_obj == 0 {
        return false;
    }
    let primary = peek(weapon_obj + 0x78, 8).unwrap_or(0) as usize;
    let mut filled = refill_weapon_ptr(base, primary);

    if let Some(ped_id) = peek(ped + ENTITY_ID, 4) {
        type GetVehWeapon = unsafe extern "system" fn(u32, usize, *mut usize, *mut usize) -> u8;
        let mut winfo: usize = 0;
        let mut veh_weapon: usize = 0;
        // SAFETY: verified at load (`VEH_GET_WEAPON` = `FUN_140b19100`).
        let has_veh = unsafe { game::<GetVehWeapon>(base, VEH_GET_WEAPON)(ped_id as u32, weapon_obj, &mut winfo, &mut veh_weapon) };
        if has_veh != 0 && veh_weapon != 0 && veh_weapon != primary {
            filled |= refill_weapon_ptr(base, veh_weapon);
        }
    }
    filled
}

fn refill_stamina_once(base: usize, ped: usize) -> Option<(f32, f32)> {
    let id = peek(ped + ENTITY_ID, 4)? as u32;
    // SAFETY: verified at load (`ECS_SLOT46` = `ECS_GetComponentSlot46`).
    let comp46 = unsafe { game::<EntityToComponent>(base, ECS_SLOT46)(id) };
    if comp46 == 0 {
        return None;
    }
    let task_tree = peek(comp46 + 0x650, 8)? as usize;
    if task_tree == 0 {
        return None;
    }
    type TaskTreeFind = unsafe extern "system" fn(usize, u64) -> usize;
    // SAFETY: verified at load (`TASK_TREE_FIND` = `FUN_144f3ea40`; task type `0x84` = ped motion task).
    let motion_task = unsafe { game::<TaskTreeFind>(base, TASK_TREE_FIND)(task_tree, 0x84) };
    if motion_task == 0 {
        return None;
    }
    let cur = f32::from_bits(peek(motion_task + 0x378, 4)? as u32);
    if !cur.is_finite() {
        return None;
    }
    let mut peak = f32::from_bits(STAMINA_PEAK.load(Relaxed));
    if cur > 0.0 && cur <= 10_000.0 && cur > peak {
        STAMINA_PEAK.store(cur.to_bits(), Relaxed);
        peak = cur;
    }
    // Adapt seamlessly whether the build scales stamina in 0..1 or 0..100.
    let target = if peak > 1.5 {
        peak.max(100.0)
    } else if peak > 0.0 {
        peak.max(1.0)
    } else {
        100.0
    };
    if cur < target {
        unsafe { std::ptr::write_volatile((motion_task + 0x378) as *mut f32, target) };
    }
    Some((cur, target))
}

fn teleport_to_waypoint(base: usize, ped: usize) -> Result<String, String> {
    type GpsGet = unsafe extern "system" fn() -> usize;
    type GpsActive = unsafe extern "system" fn(usize) -> u8;
    // SAFETY: verified at load (`GPS_WAYPOINT_GET` / `GPS_WAYPOINT_ACTIVE`).
    let gps = unsafe { game::<GpsGet>(base, GPS_WAYPOINT_GET)() };
    if gps == 0 || unsafe { game::<GpsActive>(base, GPS_WAYPOINT_ACTIVE)(gps) } == 0 {
        return Err("No map waypoint is set. Place a waypoint on the map first.".to_owned());
    }
    let wx = peek(gps + 0x14, 4).map(|v| f32::from_bits(v as u32)).ok_or("Waypoint X coordinate unreadable.")?;
    let wy = peek(gps + 0x18, 4).map(|v| f32::from_bits(v as u32)).ok_or("Waypoint Y coordinate unreadable.")?;
    if !wx.is_finite() || !wy.is_finite() {
        return Err("Waypoint coordinates are not finite.".to_owned());
    }

    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    let (target, in_vehicle) = if vehicle != 0 { (vehicle, true) } else { (ped, false) };

    type GroundZ = unsafe extern "system" fn(f32, f32) -> f32;
    let gz = unsafe { game::<GroundZ>(base, GET_GROUND_Z)(wx, wy) };
    let target_z = if gz.is_finite() && gz > -190.0 {
        gz + if in_vehicle { 1.2 } else { 1.5 }
    } else {
        80.0
    };

    let vtable = peek(target, 8).filter(|&v| v != 0).ok_or("Target entity vtable unreadable.")? as usize;
    let set_matrix_fn = peek(vtable + 0x170, 8).filter(|&f| f != 0).ok_or("SetMatrix vtable slot missing.")? as usize;

    let mut fwd_x = peek(target + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let mut fwd_y = peek(target + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let len = (fwd_x * fwd_x + fwd_y * fwd_y).sqrt();
    if len > 1e-4 {
        fwd_x /= len;
        fwd_y /= len;
    } else {
        fwd_x = 0.0;
        fwd_y = 1.0;
    }

    // Pack world (wx, wy, target_z) into RAGE 32 m sector-relative col3
    // (matches `CHEAT_PlaceSpawnedVehicleCallback`).
    let sec_x = (wx / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    let sec_y = (wy / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    let loc_x = wx - f32::from(sec_x) * 32.0;
    let loc_y = wy - f32::from(sec_y) * 32.0;
    let w_bits = u32::from(sec_x as u16) | (u32::from(sec_y as u16) << 16);

    #[repr(C, align(16))]
    struct Mat4([u8; 64]);
    let mut m = Mat4([0u8; 64]);
    let put_f32 = |buf: &mut [u8], off: usize, v: f32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    // Col 0: Right
    put_f32(&mut m.0, 0x00, fwd_y);
    put_f32(&mut m.0, 0x04, -fwd_x);
    // Col 1: Forward
    put_f32(&mut m.0, 0x10, fwd_x);
    put_f32(&mut m.0, 0x14, fwd_y);
    // Col 2: Up
    put_f32(&mut m.0, 0x28, 1.0);
    // Col 3: Sector-packed world position
    put_f32(&mut m.0, 0x30, loc_x);
    put_f32(&mut m.0, 0x34, loc_y);
    put_f32(&mut m.0, 0x38, target_z);
    m.0[0x3c..0x40].copy_from_slice(&w_bits.to_le_bytes());

    type SetMatrix = unsafe extern "system" fn(usize, *const Mat4, u8, u8, u8);
    // SAFETY: same virtual call (`vtable[+0x170]`) as `flip_vehicle` / `CHEAT_PlaceSpawnedVehicleCallback`.
    unsafe { std::mem::transmute::<usize, SetMatrix>(set_matrix_fn)(target, &m, 1, 1, 0) };
    if let Some(flags) = peek(target + ENTITY_FROZEN_BYTE, 1)
        && flags & 1 != 0
    {
        unsafe { std::ptr::write_volatile((target + ENTITY_FROZEN_BYTE) as *mut u8, (flags as u8) & !1) };
    }
    Ok(format!(
        "Teleported {} to waypoint ({wx:.0}, {wy:.0}, z={target_z:.1}).",
        if in_vehicle { "vehicle" } else { "player" }
    ))
}

// ---------------------------------------------------------------------------
// Instant Full-Map Fog-of-War Reveal
// ---------------------------------------------------------------------------

fn reveal_map(base: usize, on: bool) -> Result<String, String> {
    if peek(base + FOG_REVEAL_SRC, 1).is_none() || peek(base + FOG_REVEAL_DRAW, 1).is_none() {
        return Err("Map fog-of-war flags are not readable.".to_owned());
    }
    let val = u8::from(on);
    // SAFETY: verified `FOG_DRAW_CHECK` (`0x10dd0f8`) and `FOG_SYNC_CHECK` (`0x0963960`);
    // `DAT_147457cb1` is synced each frame to `DAT_147457cd0` to gate pause-map & minimap fog.
    unsafe {
        std::ptr::write_volatile((base + FOG_REVEAL_SRC) as *mut u8, val);
        std::ptr::write_volatile((base + FOG_REVEAL_DRAW) as *mut u8, val);
    }
    feed::set_reveal_map(on);
    Ok(if on {
        "Full map revealed (pause map & minimap fog disabled).".to_owned()
    } else {
        "Map fog-of-war restored.".to_owned()
    })
}

// ---------------------------------------------------------------------------
// Live Camera FOV Override & Free-Cam Hook (`victory_loader::camera_hook`)
// ---------------------------------------------------------------------------

struct FreeCamState {
    active: bool,
    pos: [f32; 3],
    yaw: f32,
    pitch: f32,
    last_frame: Option<Instant>,
    /// Screen-space recenter anchor while Free-Cam owns mouse aim (menu closed).
    mouse_anchor: Option<(i32, i32)>,
    /// Tracks whether we posted `WM_SETCURSOR` to hide the cursor on Free-Cam entry.
    cursor_hidden: bool,
}

static FREECAM_STATE: Mutex<FreeCamState> = Mutex::new(FreeCamState {
    active: false,
    pos: [0.0; 3],
    yaw: 0.0,
    pitch: 0.0,
    last_frame: None,
    mouse_anchor: None,
    cursor_hidden: false,
});

/// Tracks whether Free-Cam set `ENTITY_FROZEN_BYTE` bit 0 on the player ped so we
/// cleanly unfreeze when Free-Cam turns off.
static FREECAM_FROZE_PLAYER: AtomicBool = AtomicBool::new(false);

fn unfreeze_player_if_needed(base: usize) {
    if !FREECAM_FROZE_PLAYER.swap(false, Relaxed) {
        return;
    }
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    if ped != 0
        && let Some(flags) = peek(ped + ENTITY_FROZEN_BYTE, 1)
    {
        unsafe { std::ptr::write_volatile((ped + ENTITY_FROZEN_BYTE) as *mut u8, (flags as u8) & !1) };
    }
}

fn toggle_freecam(base: usize, on: bool) -> Result<String, String> {
    if !feed::camera_hooked() {
        return Err("Camera hook is not installed on this build.".to_owned());
    }
    feed::set_freecam_enabled(on);
    if on {
        if feed::freecam_freeze_player() {
            let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
            if ped != 0
                && let Some(flags) = peek(ped + ENTITY_FROZEN_BYTE, 1)
                && flags & 1 == 0
            {
                unsafe { std::ptr::write_volatile((ped + ENTITY_FROZEN_BYTE) as *mut u8, (flags as u8) | 1) };
                FREECAM_FROZE_PLAYER.store(true, Relaxed);
            }
        }
        Ok("Free-Cam enabled (Mouse aim, WASD move, E/Space up, Q/Ctrl down, Shift fast, Alt slow).".to_owned())
    } else {
        unfreeze_player_if_needed(base);
        Ok("Free-Cam disabled; camera returned to game.".to_owned())
    }
}

fn teleport_to_freecam(base: usize, ped: usize) -> Result<String, String> {
    if !feed::freecam_enabled() {
        return Err("Enable Free-Cam first to teleport to the camera position.".to_owned());
    }
    let [wx, wy, wz] = feed::freecam_pos();
    if !wx.is_finite() || !wy.is_finite() || !wz.is_finite() {
        return Err("Free-Cam position is not ready yet.".to_owned());
    }
    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    let (target, in_vehicle) = if vehicle != 0 { (vehicle, true) } else { (ped, false) };

    let vtable = peek(target, 8).filter(|&v| v != 0).ok_or("Target entity vtable unreadable.")? as usize;
    let set_matrix_fn = peek(vtable + 0x170, 8).filter(|&f| f != 0).ok_or("SetMatrix vtable slot missing.")? as usize;

    let (yaw, _) = {
        let st = FREECAM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        (st.yaw, st.pitch)
    };
    let fwd_x = yaw.sin();
    let fwd_y = yaw.cos();

    let sec_x = (wx / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    let sec_y = (wy / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    let loc_x = wx - f32::from(sec_x) * 32.0;
    let loc_y = wy - f32::from(sec_y) * 32.0;
    let w_bits = u32::from(sec_x as u16) | (u32::from(sec_y as u16) << 16);

    #[repr(C, align(16))]
    struct Mat4([u8; 64]);
    let mut m = Mat4([0u8; 64]);
    let put_f32 = |buf: &mut [u8], off: usize, v: f32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    put_f32(&mut m.0, 0x00, fwd_y);
    put_f32(&mut m.0, 0x04, -fwd_x);
    put_f32(&mut m.0, 0x10, fwd_x);
    put_f32(&mut m.0, 0x14, fwd_y);
    put_f32(&mut m.0, 0x28, 1.0);
    put_f32(&mut m.0, 0x30, loc_x);
    put_f32(&mut m.0, 0x34, loc_y);
    put_f32(&mut m.0, 0x38, wz);
    m.0[0x3c..0x40].copy_from_slice(&w_bits.to_le_bytes());

    type SetMatrix = unsafe extern "system" fn(usize, *const Mat4, u8, u8, u8);
    unsafe { std::mem::transmute::<usize, SetMatrix>(set_matrix_fn)(target, &m, 1, 1, 0) };
    Ok(format!(
        "Teleported {} to Free-Cam ({wx:.0}, {wy:.0}, z={wz:.1}).",
        if in_vehicle { "vehicle" } else { "player" }
    ))
}

#[inline]
fn key_down(vk: i32) -> bool {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    // SAFETY: Win32 query; high bit indicates key is currently held.
    (unsafe { GetAsyncKeyState(vk) } as u16 & 0x8000) != 0
}

/// Returns the foreground window if it belongs to this process.
fn freecam_foreground_window() -> Option<windows_sys::Win32::Foundation::HWND> {
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};
    let mut pid = 0u32;
    // SAFETY: Win32 window queries; null hwnd produces pid 0.
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return None;
        }
        GetWindowThreadProcessId(hwnd, &mut pid);
        (pid == GetCurrentProcessId()).then_some(hwnd)
    }
}

/// Center of `hwnd`'s client area in screen coordinates.
fn freecam_client_center(hwnd: windows_sys::Win32::Foundation::HWND) -> Option<(i32, i32)> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetWindowInfo, WINDOWINFO};
    let mut info = WINDOWINFO {
        cbSize: std::mem::size_of::<WINDOWINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: valid initialized WINDOWINFO with cbSize set.
    if unsafe { GetWindowInfo(hwnd, &mut info) } == 0 {
        return None;
    }
    let rc = info.rcClient;
    if rc.right - rc.left < 64 || rc.bottom - rc.top < 64 {
        return None;
    }
    Some((rc.left + (rc.right - rc.left) / 2, rc.top + (rc.bottom - rc.top) / 2))
}

/// Recenters the cursor at `(cx, cy)` and reads back its settled screen
/// coordinates so fractional DPI scaling never introduces drift.
fn freecam_recenter_cursor(cx: i32, cy: i32) -> Option<(i32, i32)> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetCursorPos, SetCursorPos};
    // SAFETY: recenters cursor inside our own foreground window.
    if unsafe { SetCursorPos(cx, cy) } == 0 {
        return None;
    }
    let mut settled = POINT::default();
    if unsafe { GetCursorPos(&mut settled) } == 0 {
        return None;
    }
    Some((settled.x, settled.y))
}

/// Prompts the window's UI thread to re-evaluate `WM_SETCURSOR` right away so
/// the cursor hides/reappears immediately when entering or leaving Free-Cam aim.
fn freecam_refresh_cursor(hwnd: windows_sys::Win32::Foundation::HWND) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{HTCLIENT, PostMessageW, WM_MOUSEMOVE, WM_SETCURSOR};
    let lparam = (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16);
    // SAFETY: asynchronous post to our own process's window.
    unsafe {
        let _ = PostMessageW(hwnd, WM_SETCURSOR, hwnd as usize, lparam);
    }
}

/// Per-frame hook called right before `FUN_144a247e0(cam_frame, cam_mgr, viewport)`.
/// Applies live vertical FOV override and Free-Cam transform cleanly with near-zero
/// overhead when both features are off.
pub(crate) fn camera_point(cam_frame: *mut u8, _cam_mgr: usize, viewport: usize) {
    if cam_frame.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        let base_ptr = cam_frame as usize;
        // Record native FOV from `cam_frame + 0x50` before any override.
        let mut observed_fov = 0.0_f32;
        if let Some(raw_fov) = peek(base_ptr + 0x50, 4) {
            let native_fov = f32::from_bits(raw_fov as u32);
            if native_fov.is_finite() && (5.0..=160.0).contains(&native_fov) {
                observed_fov = native_fov;
                feed::set_camera_native_fov(native_fov);
            }
        }
        static FIRST_HIT: AtomicBool = AtomicBool::new(false);
        if !FIRST_HIT.swap(true, Relaxed) {
            feed::set_camera_hooked(true);
            tracing::info!(native_fov = observed_fov, viewport = format_args!("{viewport:#x}"), "title camera: first camera frame hook hit");
        }

        // 1. Live FOV override (`0.0` = Auto/Native).
        let fov_override = feed::camera_fov_override();
        if fov_override > 0.0 {
            // SAFETY: `cam_frame + 0x50` is the verified vertical FOV float in `camFrame`.
            unsafe { std::ptr::write_volatile((base_ptr + 0x50) as *mut f32, fov_override) };
        }

        // 2. Live Free-Cam transform override.
        if !feed::freecam_enabled() {
            if let Ok(mut st) = FREECAM_STATE.try_lock()
                && st.active
            {
                st.active = false;
                st.last_frame = None;
                st.mouse_anchor = None;
                if st.cursor_hidden {
                    st.cursor_hidden = false;
                    if let Some(hwnd) = freecam_foreground_window() {
                        freecam_refresh_cursor(hwnd);
                    }
                }
                // Clear prev-frame motion-blur/slerp valid bit (bit 3 at `viewport + 0x8a0`)
                // on exit so the camera returns cleanly without a 1-frame smear.
                if viewport != 0
                    && let Some(flags) = peek(viewport + 0x8a0, 1)
                {
                    unsafe { std::ptr::write_volatile((viewport + 0x8a0) as *mut u8, (flags as u8) & !0x08) };
                }
            }
            return;
        }

        let Ok(mut st) = FREECAM_STATE.try_lock() else { return };
        if !st.active {
            // Seed Free-Cam position & orientation from the live game `camFrame`.
            let loc_x = peek(base_ptr + 0x30, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            let loc_y = peek(base_ptr + 0x34, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            let z = peek(base_ptr + 0x38, 4).map_or(20.0, |v| f32::from_bits(v as u32));
            let w_bits = peek(base_ptr + 0x3c, 4).unwrap_or(0) as u32;
            let sec_x = w_bits as i16;
            let sec_y = (w_bits >> 16) as i16;
            st.pos = [loc_x + f32::from(sec_x) * 32.0, loc_y + f32::from(sec_y) * 32.0, z];

            let fx = peek(base_ptr + 0x10, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            let fy = peek(base_ptr + 0x14, 4).map_or(1.0, |v| f32::from_bits(v as u32));
            let fz = peek(base_ptr + 0x18, 4).map_or(0.0, |v| f32::from_bits(v as u32));
            st.yaw = fx.atan2(fy);
            st.pitch = fz.clamp(-0.995, 0.995).asin();
            st.active = true;
            st.last_frame = Some(Instant::now());
            st.mouse_anchor = None;
            if viewport != 0
                && let Some(flags) = peek(viewport + 0x8a0, 1)
            {
                unsafe { std::ptr::write_volatile((viewport + 0x8a0) as *mut u8, (flags as u8) & !0x08) };
            }
        }

        let now = Instant::now();
        let dt = st
            .last_frame
            .replace(now)
            .map_or(1.0 / 60.0, |prev| prev.elapsed().as_secs_f32().clamp(0.0005, 0.1));

        let menu_open = feed::menu_open();
        let fg_hwnd = freecam_foreground_window();

        // Mouse aim:
        // - When the overlay menu is closed and game window is focused: lock &
        //   recenter the cursor automatically for direct 1:1 mouse aim.
        // - Whenever the overlay menu is open (even with Move: ON), release the
        //   cursor completely and disable Free-Cam mouse aim so UI toggles
        //   (including disabling Free-Cam) remain freely clickable.
        const VK_SHIFT: i32 = 0x10;
        const VK_CONTROL: i32 = 0x11;
        const VK_MENU: i32 = 0x12; // Alt
        const VK_SPACE: i32 = 0x20;
        const VK_LEFT: i32 = 0x25;
        const VK_UP: i32 = 0x26;
        const VK_RIGHT: i32 = 0x27;
        const VK_DOWN: i32 = 0x28;

        let slow_look = key_down(VK_MENU);
        let mouse_sens = 0.0028_f32 * if slow_look { 0.35 } else { 1.0 };

        if !menu_open
            && let Some(hwnd) = fg_hwnd
            && let Some((cx, cy)) = freecam_client_center(hwnd)
        {
            if !st.cursor_hidden {
                st.cursor_hidden = true;
                freecam_refresh_cursor(hwnd);
            }
            let mut pos = windows_sys::Win32::Foundation::POINT::default();
            // SAFETY: valid pointer to initialized POINT.
            if unsafe { windows_sys::Win32::UI::WindowsAndMessaging::GetCursorPos(&mut pos) } != 0 {
                if let Some((ax, ay)) = st.mouse_anchor {
                    let dx = pos.x - ax;
                    let dy = pos.y - ay;
                    if dx != 0 || dy != 0 {
                        st.yaw += (dx as f32) * mouse_sens;
                        st.pitch -= (dy as f32) * mouse_sens;
                        st.mouse_anchor = freecam_recenter_cursor(cx, cy);
                    }
                } else {
                    st.mouse_anchor = freecam_recenter_cursor(cx, cy);
                }
            }
        } else {
            st.mouse_anchor = None;
            if st.cursor_hidden {
                st.cursor_hidden = false;
                if let Some(hwnd) = fg_hwnd {
                    freecam_refresh_cursor(hwnd);
                }
            }
        }

        // Process flight keys when the F1 drawer is closed or Move passthrough is ON,
        // so menu navigation and search boxes never fight with Free-Cam movement.
        if (!menu_open || feed::menu_passthrough()) && fg_hwnd.is_some() {
            let rot_speed = 1.65_f32 * if slow_look { 0.35 } else { 1.0 };
            if key_down(VK_LEFT) || key_down(0x4A) {
                st.yaw -= rot_speed * dt;
            }
            if key_down(VK_RIGHT) || key_down(0x4C) {
                st.yaw += rot_speed * dt;
            }
            if key_down(VK_UP) || key_down(0x49) {
                st.pitch += rot_speed * dt;
            }
            if key_down(VK_DOWN) || key_down(0x4B) {
                st.pitch -= rot_speed * dt;
            }
            st.pitch = st.pitch.clamp(-1.48, 1.48);

            let (sy, cy) = st.yaw.sin_cos();
            let (sp, cp) = st.pitch.sin_cos();
            let fwd = [cp * sy, cp * cy, sp];
            let right = [cy, -sy, 0.0];

            let mut speed = feed::freecam_speed();
            if key_down(VK_SHIFT) {
                speed *= 4.0;
            } else if slow_look {
                speed *= 0.2;
            }
            let step = speed * dt;

            if key_down(0x57) {
                // W
                st.pos[0] += fwd[0] * step;
                st.pos[1] += fwd[1] * step;
                st.pos[2] += fwd[2] * step;
            }
            if key_down(0x53) {
                // S
                st.pos[0] -= fwd[0] * step;
                st.pos[1] -= fwd[1] * step;
                st.pos[2] -= fwd[2] * step;
            }
            if key_down(0x44) {
                // D
                st.pos[0] += right[0] * step;
                st.pos[1] += right[1] * step;
            }
            if key_down(0x41) {
                // A
                st.pos[0] -= right[0] * step;
                st.pos[1] -= right[1] * step;
            }
            if key_down(0x45) || key_down(VK_SPACE) {
                // E / Space
                st.pos[2] += step;
            }
            if key_down(0x51) || key_down(VK_CONTROL) {
                // Q / Ctrl
                st.pos[2] -= step;
            }
        }

        let (sy, cy) = st.yaw.sin_cos();
        let (sp, cp) = st.pitch.sin_cos();
        let right = [cy, -sy, 0.0, 0.0];
        let fwd = [cp * sy, cp * cy, sp, 0.0];
        let up = [-sp * sy, -sp * cy, cp, 0.0];

        let [wx, wy, wz] = st.pos;
        let sec_x = (wx / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        let sec_y = (wy / 32.0).trunc().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        let loc_x = wx - f32::from(sec_x) * 32.0;
        let loc_y = wy - f32::from(sec_y) * 32.0;
        let w_bits = u32::from(sec_x as u16) | (u32::from(sec_y as u16) << 16);
        let pos = [loc_x, loc_y, wz, f32::from_bits(w_bits)];

        // SAFETY: `cam_frame[0x00..0x40]` is the verified 4x4 camera basis & sector position.
        unsafe {
            let dst = cam_frame as *mut [f32; 4];
            std::ptr::write_volatile(dst.add(0), right);
            std::ptr::write_volatile(dst.add(1), fwd);
            std::ptr::write_volatile(dst.add(2), up);
            std::ptr::write_volatile(dst.add(3), pos);
        }
        feed::set_freecam_pos(st.pos);
    });
}

// ---------------------------------------------------------------------------
// Live Tunable Manager (`DAT_14875b708` + RAGE `parStructure` Reflection)
// ---------------------------------------------------------------------------

/// Remembers each discovered `(obj_ptr, offset)` original value so Reset Field
/// and Reset Group always restore the exact initial value from the game's data.
static TUNABLE_ORIGINALS: OnceLock<Mutex<HashMap<(usize, u32), TunableValue>>> = OnceLock::new();

fn tunable_originals() -> &'static Mutex<HashMap<(usize, u32), TunableValue>> {
    TUNABLE_ORIGINALS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn tunable_value_size(val: &TunableValue) -> u32 {
    match val {
        TunableValue::Bool(_) | TunableValue::I8(_) | TunableValue::U8(_) => 1,
        TunableValue::I16(_) | TunableValue::U16(_) => 2,
        TunableValue::I32(_) | TunableValue::U32(_) | TunableValue::F32(_) => 4,
        TunableValue::I64(_) | TunableValue::U64(_) | TunableValue::F64(_) | TunableValue::Vec2(_) => 8,
        TunableValue::Vec3(_) => 12,
        TunableValue::Vec4(_) => 16,
    }
}

fn read_tunable_value(obj: usize, offset: u32, struct_size: u32, mtype: u8) -> Option<TunableValue> {
    let addr = obj.checked_add(offset as usize)?;
    let fits = |n: u32| offset.checked_add(n).is_some_and(|end| end <= struct_size);
    match mtype {
        0 if fits(1) => Some(TunableValue::Bool(peek(addr, 1)? != 0)),
        1 if fits(1) => Some(TunableValue::I8(peek(addr, 1)? as u8 as i8)),
        2 if fits(1) => Some(TunableValue::U8(peek(addr, 1)? as u8)),
        3 if fits(2) => Some(TunableValue::I16(peek(addr, 2)? as u16 as i16)),
        4 if fits(2) => Some(TunableValue::U16(peek(addr, 2)? as u16)),
        5 if fits(4) => Some(TunableValue::I32(peek(addr, 4)? as u32 as i32)),
        6 if fits(4) => Some(TunableValue::U32(peek(addr, 4)? as u32)),
        7 if fits(4) => {
            let v = f32::from_bits(peek(addr, 4)? as u32);
            v.is_finite().then_some(TunableValue::F32(v))
        }
        28 if fits(8) => Some(TunableValue::I64(peek(addr, 8)? as i64)),
        29 if fits(8) => Some(TunableValue::U64(peek(addr, 8)?)),
        31 if fits(8) => {
            let v = f64::from_bits(peek(addr, 8)?);
            v.is_finite().then_some(TunableValue::F64(v))
        }
        8 | 19 | 35 if fits(8) => {
            let x = f32::from_bits(peek(addr, 4)? as u32);
            let y = f32::from_bits(peek(addr + 4, 4)? as u32);
            (x.is_finite() && y.is_finite()).then_some(TunableValue::Vec2([x, y]))
        }
        9 | 20 | 36 | 40 if fits(12) => {
            let x = f32::from_bits(peek(addr, 4)? as u32);
            let y = f32::from_bits(peek(addr + 4, 4)? as u32);
            let z = f32::from_bits(peek(addr + 8, 4)? as u32);
            (x.is_finite() && y.is_finite() && z.is_finite()).then_some(TunableValue::Vec3([x, y, z]))
        }
        10 | 21 | 37 if fits(16) => {
            let x = f32::from_bits(peek(addr, 4)? as u32);
            let y = f32::from_bits(peek(addr + 4, 4)? as u32);
            let z = f32::from_bits(peek(addr + 8, 4)? as u32);
            let w = f32::from_bits(peek(addr + 12, 4)? as u32);
            (x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite()).then_some(TunableValue::Vec4([x, y, z, w]))
        }
        _ => None,
    }
}

unsafe fn write_tunable_value(addr: usize, value: &TunableValue) {
    // SAFETY: caller verified `obj` is registered in `DAT_14875b708` and `offset + size <= struct_size`.
    unsafe {
        match *value {
            TunableValue::Bool(v) => std::ptr::write_volatile(addr as *mut u8, u8::from(v)),
            TunableValue::I8(v) => std::ptr::write_volatile(addr as *mut i8, v),
            TunableValue::U8(v) => std::ptr::write_volatile(addr as *mut u8, v),
            TunableValue::I16(v) => std::ptr::write_volatile(addr as *mut i16, v),
            TunableValue::U16(v) => std::ptr::write_volatile(addr as *mut u16, v),
            TunableValue::I32(v) => std::ptr::write_volatile(addr as *mut i32, v),
            TunableValue::U32(v) => std::ptr::write_volatile(addr as *mut u32, v),
            TunableValue::I64(v) => std::ptr::write_volatile(addr as *mut i64, v),
            TunableValue::U64(v) => std::ptr::write_volatile(addr as *mut u64, v),
            TunableValue::F32(v) => std::ptr::write_volatile(addr as *mut f32, v),
            TunableValue::F64(v) => std::ptr::write_volatile(addr as *mut f64, v),
            TunableValue::Vec2(v) => {
                std::ptr::write_volatile(addr as *mut f32, v[0]);
                std::ptr::write_volatile((addr + 4) as *mut f32, v[1]);
            }
            TunableValue::Vec3(v) => {
                std::ptr::write_volatile(addr as *mut f32, v[0]);
                std::ptr::write_volatile((addr + 4) as *mut f32, v[1]);
                std::ptr::write_volatile((addr + 8) as *mut f32, v[2]);
            }
            TunableValue::Vec4(v) => {
                std::ptr::write_volatile(addr as *mut f32, v[0]);
                std::ptr::write_volatile((addr + 4) as *mut f32, v[1]);
                std::ptr::write_volatile((addr + 8) as *mut f32, v[2]);
                std::ptr::write_volatile((addr + 12) as *mut f32, v[3]);
            }
        }
    }
}

/// Cached identifier matches harvested once at runtime from the loaded title image's `.rdata`.
static HARVESTED_TUNABLE_NAMES: OnceLock<HashMap<u32, String>> = OnceLock::new();

/// Decodes a RAGE XOR-obfuscated `parStructure` / `parMember` string returned by
/// `FUN_144da7f20` (matching `FUN_141a41050`: `len = ptr[0]`, `plain[i] = enc[i] ^ (-0x62 * (i + 1))`).
fn decode_par_obf_name(ptr: usize) -> Option<String> {
    if ptr == 0 {
        return None;
    }
    let len = peek(ptr, 1)? as usize;
    if len == 0 || len > 128 {
        return None;
    }
    let enc = read(ptr + 1, len)?;
    let mut out = Vec::with_capacity(len);
    let mut key: u8 = 0;
    for b in enc {
        key = key.wrapping_sub(0x62);
        let ch = b ^ key;
        if !(0x20..=0x7e).contains(&ch) {
            return None;
        }
        out.push(ch);
    }
    String::from_utf8(out).ok()
}

/// Scans read-only non-executable PE sections of the loaded title image once at runtime
/// for identifier tokens `[A-Za-z_][A-Za-z0-9_]{2,63}` whose literal or lowercase JOAAT-32
/// hash matches any tunable field/object hash in `needed`.
fn harvest_image_identifiers(base: usize, needed: &HashSet<u32>) -> HashMap<u32, String> {
    let mut found = HashMap::new();
    if needed.is_empty() {
        return found;
    }
    // Parse DOS + PE64 section headers via safe `peek`.
    if peek(base, 2) != Some(0x5a4d) {
        return found;
    }
    let e_lfanew = peek(base + 0x3c, 4).unwrap_or(0) as usize;
    if e_lfanew == 0 || e_lfanew > 0x4000 || peek(base + e_lfanew, 4) != Some(0x0000_4550) {
        return found;
    }
    let num_sections = (peek(base + e_lfanew + 6, 2).unwrap_or(0) as usize).min(32);
    let opt_hdr_size = peek(base + e_lfanew + 20, 2).unwrap_or(0) as usize;
    let sec_table = base + e_lfanew + 24 + opt_hdr_size;

    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
    const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;
    const CHUNK: usize = 64 * 1024;

    let mut consider = |tok: &str| {
        if tok.len() < 3 || tok.len() > 64 {
            return;
        }
        let h_lit = feed::joaat_literal(tok);
        if needed.contains(&h_lit) {
            found.entry(h_lit).or_insert_with(|| tok.to_owned());
        }
        let h_low = feed::joaat_lower(tok);
        if needed.contains(&h_low) {
            found.entry(h_low).or_insert_with(|| tok.to_owned());
        }
        // RAGE `parMember` names often omit a leading `m_` / `ms_` / `sm_` prefix.
        if let Some(stripped) = tok.strip_prefix("m_").or_else(|| tok.strip_prefix("ms_")).or_else(|| tok.strip_prefix("sm_"))
            && stripped.len() >= 3
        {
            let hs_lit = feed::joaat_literal(stripped);
            if needed.contains(&hs_lit) {
                found.entry(hs_lit).or_insert_with(|| stripped.to_owned());
            }
            let hs_low = feed::joaat_lower(stripped);
            if needed.contains(&hs_low) {
                found.entry(hs_low).or_insert_with(|| stripped.to_owned());
            }
        }
    };

    for si in 0..num_sections {
        let sh = sec_table + si * 40;
        let chars = peek(sh + 36, 4).unwrap_or(0) as u32;
        if (chars & IMAGE_SCN_MEM_READ) == 0 || (chars & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_EXECUTE)) != 0 {
            continue;
        }
        let va = peek(sh + 12, 4).unwrap_or(0) as usize;
        let vsize = (peek(sh + 8, 4).unwrap_or(0) as usize).min(64 * 1024 * 1024);
        if va == 0 || vsize == 0 {
            continue;
        }

        let mut off = 0usize;
        while off < vsize {
            let len = (vsize - off).min(CHUNK);
            if let Some(buf) = read(base + va + off, len) {
                let mut i = 0usize;
                while i < buf.len() {
                    let b = buf[i];
                    if b.is_ascii_alphabetic() || b == b'_' {
                        let start = i;
                        i += 1;
                        while i < buf.len() && (buf[i].is_ascii_alphanumeric() || buf[i] == b'_') {
                            i += 1;
                        }
                        if i - start >= 3
                            && i - start <= 64
                            && let Ok(tok) = std::str::from_utf8(&buf[start..i])
                        {
                            consider(tok);
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            off += len;
        }
    }
    found
}

fn resolve_tunable_hash(
    base: usize,
    hash: u32,
    ns_ready: bool,
    custom: &HashMap<u32, String>,
    harvested: &HashMap<u32, String>,
    cache: &mut HashMap<u32, String>,
) -> String {
    if hash == 0 {
        return String::new();
    }
    if let Some(hit) = cache.get(&hash) {
        return hit.clone();
    }
    // 1. User inline renames & `tunable_names.txt` (highest priority).
    if let Some(name) = custom.get(&hash) {
        cache.insert(hash, name.clone());
        return name.clone();
    }
    // 2. RAGE obfuscated `parStructure` / `parMember` table (`FUN_144da7f20`).
    type FindObf = unsafe extern "system" fn(u32) -> usize;
    let obf_ptr = unsafe { game::<FindObf>(base, PAR_FIND_OBF_NAME)(hash) };
    if let Some(name) = decode_par_obf_name(obf_ptr) {
        cache.insert(hash, name.clone());
        return name;
    }
    // 3. RAGE live `atHashString` namespaces (`0x1e` parser, `0x00` default, `0x01` literal).
    if ns_ready {
        type FindNs = unsafe extern "system" fn(u32, u32) -> usize;
        for ns in [0x1eu32, 0x00, 0x01] {
            let ptr = unsafe { game::<FindNs>(base, AT_HASH_NS_FIND)(ns, hash) };
            if let Some(name) = read_cstr(ptr, 128) {
                cache.insert(hash, name.clone());
                return name;
            }
        }
    }
    // 4. Auto-harvested identifiers from the loaded title image's `.rdata`.
    if let Some(name) = harvested.get(&hash) {
        cache.insert(hash, name.clone());
        return name.clone();
    }
    cache.insert(hash, String::new());
    String::new()
}

fn scan_tunables(base: usize) -> Result<String, String> {
    let mgr = peek(base + TUNABLE_MGR, 8).unwrap_or(0) as usize;
    if mgr == 0 {
        return Err("Live Tunable Manager is not initialized yet.".to_owned());
    }
    let groups_ptr = peek(mgr, 8).unwrap_or(0) as usize;
    let groups_count = (peek(mgr + 8, 2).unwrap_or(0) as u16).min(2048);
    if groups_ptr == 0 || groups_count == 0 {
        return Err("No tunable groups registered yet.".to_owned());
    }

    type GetParStruct = unsafe extern "system" fn(usize) -> usize;
    let mut originals = tunable_originals().lock().unwrap_or_else(|e| e.into_inner());
    let mut groups: Vec<TunableGroup> = Vec::with_capacity(groups_count as usize);
    let mut needed_hashes: HashSet<u32> = HashSet::new();
    let mut total_fields = 0usize;

    for gi in 0..groups_count {
        let group_ptr = peek(groups_ptr + gi as usize * 8, 8).unwrap_or(0) as usize;
        if group_ptr == 0 {
            continue;
        }
        let flag = peek(group_ptr, 4).unwrap_or(0) as u32;
        let name_ptr = peek(group_ptr + 8, 8).unwrap_or(0) as usize;
        let name = read_cstr(name_ptr, 128).unwrap_or_else(|| format!("Group #{gi}"));
        let items_ptr = peek(group_ptr + 0x10, 8).unwrap_or(0) as usize;
        let items_count = (peek(group_ptr + 0x18, 2).unwrap_or(0) as u16).min(512);

        let mut fields = Vec::new();
        if items_ptr != 0 {
            for oi in 0..items_count {
                let obj = peek(items_ptr + oi as usize * 8, 8).unwrap_or(0) as usize;
                if obj == 0 {
                    continue;
                }
                let obj_hash = peek(obj + 8, 4).unwrap_or(0) as u32;
                if obj_hash != 0 {
                    needed_hashes.insert(obj_hash);
                }
                // SAFETY: verified at load (`TUNABLE_GET_PAR_STRUCT` = `FUN_141068db0`).
                let root_struct = unsafe { game::<GetParStruct>(base, TUNABLE_GET_PAR_STRUCT)(obj) };
                if root_struct == 0 {
                    continue;
                }
                let root_size = peek(root_struct + 0x70, 4).unwrap_or(0) as u32;
                if root_size == 0 || root_size > 0x10_0000 {
                    continue;
                }

                let mut seen_offsets: HashSet<u32> = HashSet::new();
                let mut cur_struct = root_struct;
                for _depth in 0..8 {
                    if cur_struct == 0 {
                        break;
                    }
                    let struct_hash = peek(cur_struct + 0x68, 4).unwrap_or(0) as u32;
                    if struct_hash != 0 {
                        needed_hashes.insert(struct_hash);
                    }
                    let members_ptr = peek(cur_struct + 0x20, 8).unwrap_or(0) as usize;
                    let members_count = (peek(cur_struct + 0x28, 2).unwrap_or(0) as u16).min(512);
                    if members_ptr != 0 {
                        for mi in 0..members_count {
                            let member = peek(members_ptr + mi as usize * 8, 8).unwrap_or(0) as usize;
                            if member == 0 {
                                continue;
                            }
                            let data = peek(member + 8, 8).unwrap_or(0) as usize;
                            if data == 0 {
                                continue;
                            }
                            let offset_u64 = peek(data + 0x10, 8).unwrap_or(u64::MAX);
                            if offset_u64 >= u64::from(root_size) {
                                continue;
                            }
                            let offset = offset_u64 as u32;
                            if !seen_offsets.insert(offset) {
                                continue;
                            }
                            let name_hash = peek(data + 0x18, 4).unwrap_or(0) as u32;
                            if name_hash != 0 {
                                needed_hashes.insert(name_hash);
                            }
                            let mtype = peek(data + 0x1c, 1).unwrap_or(0xff) as u8;
                            let Some(value) = read_tunable_value(obj, offset, root_size, mtype) else {
                                continue;
                            };
                            let original = originals.entry((obj, offset)).or_insert_with(|| value.clone()).clone();
                            fields.push(TunableField {
                                obj_ptr: obj,
                                obj_index: oi,
                                obj_hash,
                                obj_name: String::new(),
                                struct_hash,
                                offset,
                                name_hash,
                                name: String::new(),
                                value,
                                original,
                            });
                        }
                    }
                    cur_struct = peek(cur_struct + 8, 8).unwrap_or(0) as usize;
                }
            }
        }
        fields.sort_by_key(|f| (f.obj_index, f.offset));
        total_fields += fields.len();
        groups.push(TunableGroup {
            name,
            flag,
            object_count: items_count,
            fields,
        });
    }
    drop(originals);

    // Resolve names via 4-layer resolver: custom/tunable_names.txt -> RAGE obfuscated
    // parser names -> RAGE atHashString namespaces -> one-time `.rdata` identifier harvest.
    let custom = feed::reload_custom_tunable_names();
    let harvested = HARVESTED_TUNABLE_NAMES.get_or_init(|| harvest_image_identifiers(base, &needed_hashes));
    let ns_ready = peek(base + AT_HASH_NS_TABLES, 8).unwrap_or(0) != 0
        && peek(base + AT_HASH_NS_INFO, 8).unwrap_or(0) != 0;
    let mut resolve_cache: HashMap<u32, String> = HashMap::with_capacity(needed_hashes.len());
    let mut named_fields = 0usize;

    for g in &mut groups {
        for f in &mut g.fields {
            f.name = resolve_tunable_hash(base, f.name_hash, ns_ready, &custom, harvested, &mut resolve_cache);
            if !f.name.is_empty() {
                named_fields += 1;
            }
            let mut oname = resolve_tunable_hash(base, f.obj_hash, ns_ready, &custom, harvested, &mut resolve_cache);
            if oname.is_empty() {
                oname = resolve_tunable_hash(base, f.struct_hash, ns_ready, &custom, harvested, &mut resolve_cache);
            }
            f.obj_name = oname;
        }
    }

    groups.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()));
    let n_groups = groups.len();
    feed::publish_tunables(groups);
    Ok(format!("Loaded {n_groups} tunable groups ({total_fields} fields, {named_fields} named)."))
}

fn apply_tunable_edits(base: usize) -> Result<String, String> {
    let edits = feed::take_tunable_edits();
    if edits.is_empty() {
        return Ok("No pending tunable edits.".to_owned());
    }
    let mgr = peek(base + TUNABLE_MGR, 8).unwrap_or(0) as usize;
    if mgr == 0 {
        return Err("Live Tunable Manager is not initialized yet.".to_owned());
    }
    let groups_ptr = peek(mgr, 8).unwrap_or(0) as usize;
    let groups_count = (peek(mgr + 8, 2).unwrap_or(0) as u16).min(2048);
    if groups_ptr == 0 || groups_count == 0 {
        return Err("No tunable groups registered.".to_owned());
    }

    // Build a verified map of every currently live object pointer -> (group_name, struct_size).
    type GetParStruct = unsafe extern "system" fn(usize) -> usize;
    let mut live_objs: HashMap<usize, (String, u32)> = HashMap::new();
    for gi in 0..groups_count {
        let group_ptr = peek(groups_ptr + gi as usize * 8, 8).unwrap_or(0) as usize;
        if group_ptr == 0 {
            continue;
        }
        let name_ptr = peek(group_ptr + 8, 8).unwrap_or(0) as usize;
        let name = read_cstr(name_ptr, 128).unwrap_or_else(|| format!("Group #{gi}"));
        let items_ptr = peek(group_ptr + 0x10, 8).unwrap_or(0) as usize;
        let items_count = (peek(group_ptr + 0x18, 2).unwrap_or(0) as u16).min(512);
        if items_ptr == 0 {
            continue;
        }
        for oi in 0..items_count {
            let obj = peek(items_ptr + oi as usize * 8, 8).unwrap_or(0) as usize;
            if obj == 0 {
                continue;
            }
            let par_struct = unsafe { game::<GetParStruct>(base, TUNABLE_GET_PAR_STRUCT)(obj) };
            let size = if par_struct != 0 { peek(par_struct + 0x70, 4).unwrap_or(0) as u32 } else { 0 };
            if size > 0 && size <= 0x10_0000 {
                live_objs.insert(obj, (name.clone(), size));
            }
        }
    }

    let mut touched_objs: HashSet<usize> = HashSet::new();
    let mut applied = 0usize;
    let originals = tunable_originals().lock().unwrap_or_else(|e| e.into_inner());

    for edit in edits {
        match edit {
            TunableEdit::SetField { obj_ptr, offset, value } => {
                if let Some((_, size)) = live_objs.get(&obj_ptr)
                    && offset.checked_add(tunable_value_size(&value)).is_some_and(|end| end <= *size)
                {
                    unsafe { write_tunable_value(obj_ptr + offset as usize, &value) };
                    touched_objs.insert(obj_ptr);
                    applied += 1;
                }
            }
            TunableEdit::ResetGroup { group_name } => {
                for (&(obj_ptr, offset), orig_val) in originals.iter() {
                    if let Some((gname, size)) = live_objs.get(&obj_ptr)
                        && *gname == group_name
                        && offset.checked_add(tunable_value_size(orig_val)).is_some_and(|end| end <= *size)
                    {
                        unsafe { write_tunable_value(obj_ptr + offset as usize, orig_val) };
                        touched_objs.insert(obj_ptr);
                        applied += 1;
                    }
                }
            }
        }
    }
    drop(originals);

    // Notify each modified tunable object via `vtable[1]` (`PostLoad` / `OnTunablesChanged`,
    // matching `FUN_141b56690` — no-op `ret` on objects that don't override it).
    type NotifyFn = unsafe extern "system" fn(usize);
    for obj in touched_objs {
        if let Some(vt) = peek(obj, 8).filter(|&v| v != 0)
            && let Some(notify) = peek(vt as usize + 8, 8).filter(|&f| f != 0)
        {
            unsafe { std::mem::transmute::<usize, NotifyFn>(notify as usize)(obj) };
        }
    }

    let _ = scan_tunables(base);
    if applied == 0 {
        Err("Tunable object is no longer live; click Refresh.".to_owned())
    } else {
        Ok(format!("Applied {applied} live tunable change{}.", if applied == 1 { "" } else { "s" }))
    }
}

// ---------------------------------------------------------------------------
// Fixed Grounded Non-Frozen Vehicle Spawner + Spawn in Vehicle + Utilities
// ---------------------------------------------------------------------------

fn spawn_pool_free(base: usize) -> Option<i64> {
    let pool = peek(base + SPAWN_POOL, 8)? as usize;
    Some(peek(pool + 0xc, 4)? as u32 as i64 - peek(pool + 0x10, 4)? as u32 as i64)
}

#[repr(C, align(16))]
struct VehicleSpawnDesc {
    bytes: [u8; 0x740],
}

impl VehicleSpawnDesc {
    fn write_u8(&mut self, off: usize, v: u8) {
        self.bytes[off] = v;
    }
    fn write_u16(&mut self, off: usize, v: u16) {
        self.bytes[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u32(&mut self, off: usize, v: u32) {
        self.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn write_u64(&mut self, off: usize, v: u64) {
        self.bytes[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn write_f32(&mut self, off: usize, v: f32) {
        self.bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Callback fired by `VEHFACTORY_QueueAsyncVehicleSpawn` once the vehicle is
/// instantiated on the game thread. Unlike `CHEAT_PlaceSpawnedVehicleCallback`,
/// this does NOT freeze the vehicle 2 m in the air via `FUN_141cc8570` / `comp+0xe0 |= 2`.
extern "system" fn on_vehicle_spawned(capture: *const u32, _req_id: i32, vehicle: usize) {
    let _ = std::panic::catch_unwind(|| {
        if vehicle == 0 {
            return;
        }
        let base = BASE.load(Relaxed);
        let warp_in = !capture.is_null() && unsafe { *capture } != 0;
        if let Some(id) = peek(vehicle + ENTITY_ID, 4) {
            LAST_SPAWNED_VEH_ID.store(id as u32, Relaxed);
        }
        // Guarantee the vehicle is NOT frozen (`entity + 0xe8` bit 0).
        if let Some(flags) = peek(vehicle + ENTITY_FROZEN_BYTE, 1)
            && flags & 1 != 0
        {
            unsafe {
                let p = (vehicle + ENTITY_FROZEN_BYTE) as *mut u8;
                std::ptr::write_volatile(p, (flags as u8) & !1);
            }
        }
        if warp_in && base != 0 {
            let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
            if ped != 0 {
                type WarpSeat = unsafe extern "system" fn(usize, usize, u8, i32);
                // Seat 0 = driver seat (verified in `FUN_144c03030` -> `FUN_144c03280`).
                unsafe { game::<WarpSeat>(base, WARP_PED_INTO_VEHICLE)(ped, vehicle, 0, 0) };
                feed::cheat_outcome(
                    Cheat::SpawnVehicle { hash: 0, warp_in: true },
                    Outcome::Applied,
                    "Spawned on ground and seated in driver seat.".to_owned(),
                );
                return;
            }
        }
        feed::cheat_outcome(
            Cheat::SpawnVehicle { hash: 0, warp_in: false },
            Outcome::Applied,
            "Spawned on ground in front of you (drivable).".to_owned(),
        );
    });
}

extern "system" fn on_vehicle_spawn_failed(_capture: *const u32) {
    let _ = std::panic::catch_unwind(|| {
        feed::cheat_outcome(
            Cheat::SpawnVehicle { hash: 0, warp_in: false },
            Outcome::Refused,
            "Vehicle factory cancelled the spawn (model busy or space blocked; try again).".to_owned(),
        );
    });
}

fn spawn_vehicle_by_hash(base: usize, ped: usize, hash: u64, warp_in: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select a vehicle first.".to_owned());
    }
    type Lookup = unsafe extern "system" fn(u64, *mut u32, u8) -> usize;
    let mut index = NO_MODEL;
    let info = unsafe { game::<Lookup>(base, MODEL_LOOKUP)(hash, &mut index, 0) };
    let model_idx = index & NO_MODEL;
    if model_idx == NO_MODEL || info == 0 {
        return Err(format!("Model {hash:#018x} is not registered in the game right now."));
    }
    let before = spawn_pool_free(base);
    if before.is_some_and(|free| free <= 4) {
        return Err(format!("Vehicle pool is full ({} free slots).", before.unwrap_or(0)));
    }

    // Load model synchronously using the game's own streaming helper.
    let mut stream_req = [0u8; 16];
    type ReqLoad = unsafe extern "system" fn(*mut u8, u32);
    type IsLoaded = unsafe extern "system" fn(*const u8) -> u8;
    type ReleaseReq = unsafe extern "system" fn(*mut u8);
    unsafe { game::<ReqLoad>(base, STREAMING_REQUEST_LOAD)(stream_req.as_mut_ptr(), model_idx) };
    let loaded = unsafe { game::<IsLoaded>(base, STREAMING_IS_LOADED)(stream_req.as_ptr()) } != 0;
    if !loaded {
        unsafe { game::<ReleaseReq>(base, STREAMING_RELEASE_REQ)(stream_req.as_mut_ptr()) };
        return Err("Model is still streaming in — click Spawn again in a moment.".to_owned());
    }

    // Read player world position and horizontal forward direction.
    let mut player_pos = [0.0f32; 4];
    type GetPos = unsafe extern "system" fn(*mut [f32; 4]);
    unsafe { game::<GetPos>(base, PLAYER_WORLD_POS)(&mut player_pos) };

    let mut fwd_x = peek(ped + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let mut fwd_y = peek(ped + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let len = (fwd_x * fwd_x + fwd_y * fwd_y).sqrt();
    if len > 1e-4 {
        fwd_x /= len;
        fwd_y /= len;
    } else {
        fwd_x = 0.0;
        fwd_y = 1.0;
    }
    // Right vector orthogonal to horizontal forward (RAGE: right = fwd x up = (fwd_y, -fwd_x, 0)).
    let right_x = fwd_y;
    let right_y = -fwd_x;

    let dist = if warp_in { 4.0 } else { 6.5 };
    let spawn_x = player_pos[0] + fwd_x * dist;
    let spawn_y = player_pos[1] + fwd_y * dist;

    // Ground Z query (`FUN_140fdba70(x, y)`) + vehicle bbox bottom offset (`model_info + 0x38`),
    // matching script `CREATE_VEHICLE` (`FUN_144ab8920`).
    type GroundZ = unsafe extern "system" fn(f32, f32) -> f32;
    let ground_z = unsafe { game::<GroundZ>(base, GET_GROUND_Z)(spawn_x, spawn_y) };
    let bbox_min_z = peek(info + 0x38, 4)
        .map(|v| f32::from_bits(v as u32))
        .filter(|z| z.is_finite() && (-5.0..=0.5).contains(z))
        .unwrap_or(-0.75);
    let spawn_z = if ground_z.is_finite() && (ground_z - player_pos[2]).abs() < 25.0 {
        ground_z - bbox_min_z + 0.12
    } else {
        player_pos[2] - bbox_min_z + 0.25
    };

    // Build script-style vehicle spawn descriptor (NOT frozen, NOT 2m in air!).
    let mut desc = VehicleSpawnDesc { bytes: [0u8; 0x740] };
    type DescInit = unsafe extern "system" fn(*mut u8);
    type DescClean1 = unsafe extern "system" fn(*mut u8);
    type DescClean2 = unsafe extern "system" fn(u64);
    type QueueSpawn = unsafe extern "system" fn(*const Closure, *const Closure, *mut u8, *const [u64; 4]) -> i32;

    unsafe { game::<DescInit>(base, SPAWN_DESC_INIT)(desc.bytes.as_mut_ptr()) };
    desc.write_u16(0x730, 0x10);
    desc.write_u32(0x630, model_idx);
    // Normal script vehicle pop/ownership flags (from `FUN_144ab8920`), NOT cheat freeze flags.
    desc.write_u64(0x634, 0x0000_0007_0000_0005);
    // 4x4 transform matrix at +0x650 (Right, Forward, Up, Position).
    desc.write_f32(0x650, right_x);
    desc.write_f32(0x654, right_y);
    desc.write_f32(0x658, 0.0);
    desc.write_f32(0x65c, 0.0);
    desc.write_f32(0x660, fwd_x);
    desc.write_f32(0x664, fwd_y);
    desc.write_f32(0x668, 0.0);
    desc.write_f32(0x66c, 0.0);
    desc.write_f32(0x670, 0.0);
    desc.write_f32(0x674, 0.0);
    desc.write_f32(0x678, 1.0);
    desc.write_f32(0x67c, 0.0);
    desc.write_f32(0x680, spawn_x);
    desc.write_f32(0x684, spawn_y);
    desc.write_f32(0x688, spawn_z);
    desc.write_f32(0x68c, 0.0);
    desc.write_u8(0x691, 1);
    desc.write_u8(0x695, 1);
    desc.write_u8(0x696, 1);
    desc.write_u8(0x6c6, 1);
    desc.write_u8(0x6e0, 6);

    let warp_capture: u32 = u32::from(warp_in);
    let fail_capture: u32 = 0;
    let on_spawn = Closure {
        data: (&warp_capture as *const u32).cast(),
        invoke: on_vehicle_spawned as *const () as usize,
        manage: base + COPY_U32,
        finish: base + NOTHING,
    };
    let on_fail = Closure {
        data: (&fail_capture as *const u32).cast(),
        invoke: on_vehicle_spawn_failed as *const () as usize,
        manage: base + COPY_U32,
        finish: base + NOTHING,
    };
    let zero_extra = [0u64; 4];

    let req_id = unsafe { game::<QueueSpawn>(base, VEHFACTORY_QUEUE_SPAWN)(&on_spawn, &on_fail, desc.bytes.as_mut_ptr(), &zero_extra) };

    // Clean up descriptor & streaming request just like `CHEAT_SpawnVehicleByModelHash`.
    desc.write_u64(0x350, 0x16);
    unsafe { game::<DescClean1>(base, SPAWN_DESC_CLEANUP1)(desc.bytes.as_mut_ptr().add(0x280)) };
    desc.write_u64(0x158, 0x10);
    let sub_obj = u64::from_le_bytes(desc.bytes[0x130..0x138].try_into().unwrap_or_default());
    unsafe { game::<DescClean2>(base, SPAWN_DESC_CLEANUP2)(sub_obj) };
    unsafe { game::<ReleaseReq>(base, STREAMING_RELEASE_REQ)(stream_req.as_mut_ptr()) };

    if req_id == -1 {
        return Err("Vehicle factory refused the spawn request (try again in open space).".to_owned());
    }
    Ok(if warp_in {
        format!("Spawning vehicle on ground (z={spawn_z:.1}) and seating you inside...")
    } else {
        format!("Spawning vehicle on ground (z={spawn_z:.1}) in front of you...")
    })
}

fn flip_vehicle(base: usize) -> Result<String, String> {
    let vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    if vehicle == 0 {
        return Err("You are not in a vehicle.".to_owned());
    }
    let vtable = peek(vehicle, 8).filter(|&v| v != 0).ok_or("Vehicle vtable unreadable.")? as usize;
    let set_matrix_fn = peek(vtable + 0x170, 8).filter(|&f| f != 0).ok_or("SetMatrix vtable slot missing.")? as usize;
    let raw_pos = read(vehicle + 0x70, 16).ok_or("Vehicle position unreadable.")?;

    let mut fwd_x = peek(vehicle + 0x50, 4).map_or(0.0, |v| f32::from_bits(v as u32));
    let mut fwd_y = peek(vehicle + 0x54, 4).map_or(1.0, |v| f32::from_bits(v as u32));
    let len = (fwd_x * fwd_x + fwd_y * fwd_y).sqrt();
    if len > 1e-4 {
        fwd_x /= len;
        fwd_y /= len;
    } else {
        fwd_x = 0.0;
        fwd_y = 1.0;
    }

    #[repr(C, align(16))]
    struct Mat4([u8; 64]);
    let mut m = Mat4([0u8; 64]);
    let put_f32 = |buf: &mut [u8], off: usize, v: f32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    // Col 0: Right
    put_f32(&mut m.0, 0x00, fwd_y);
    put_f32(&mut m.0, 0x04, -fwd_x);
    // Col 1: Forward
    put_f32(&mut m.0, 0x10, fwd_x);
    put_f32(&mut m.0, 0x14, fwd_y);
    // Col 2: Up
    put_f32(&mut m.0, 0x28, 1.0);
    // Col 3: Sector-packed position copied verbatim, with Z bumped +0.6 m
    m.0[0x30..0x40].copy_from_slice(&raw_pos);
    let cur_z = f32::from_le_bytes(raw_pos[8..12].try_into().unwrap_or_default());
    put_f32(&mut m.0, 0x38, cur_z + 0.6);

    type SetMatrix = unsafe extern "system" fn(usize, *const Mat4, u8, u8, u8);
    // SAFETY: same virtual call (`vtable[+0x170]`) as `CHEAT_PlaceSpawnedVehicleCallback`.
    unsafe { std::mem::transmute::<usize, SetMatrix>(set_matrix_fn)(vehicle, &m, 1, 1, 0) };
    // Ensure unfrozen.
    if let Some(flags) = peek(vehicle + ENTITY_FROZEN_BYTE, 1)
        && flags & 1 != 0
    {
        unsafe { std::ptr::write_volatile((vehicle + ENTITY_FROZEN_BYTE) as *mut u8, (flags as u8) & !1) };
    }
    Ok("Flipped vehicle upright.".to_owned())
}

fn delete_vehicle(base: usize) -> Result<String, String> {
    let mut vehicle = peek(base + PLAYER_VEHICLE, 8).unwrap_or(0) as usize;
    let mut label = "current vehicle";
    if vehicle == 0 {
        let last_id = LAST_SPAWNED_VEH_ID.load(Relaxed);
        if last_id != 0 {
            vehicle = unsafe { game::<EntityToComponent>(base, RESOLVE_ENTITY_ID)(last_id) };
            label = "last spawned vehicle";
        }
    }
    if vehicle == 0 {
        return Err("No current or last spawned vehicle to delete.".to_owned());
    }
    type DelEntity = unsafe extern "system" fn(usize, u8);
    unsafe { game::<DelEntity>(base, ENTITY_DELETE_DEFERRED)(vehicle, 0) };
    if label == "last spawned vehicle" {
        LAST_SPAWNED_VEH_ID.store(0, Relaxed);
    }
    Ok(format!("Deleted {label}."))
}

fn warp_into_last_vehicle(base: usize, ped: usize) -> Result<String, String> {
    let last_id = LAST_SPAWNED_VEH_ID.load(Relaxed);
    if last_id == 0 {
        return Err("No spawned vehicle recorded yet.".to_owned());
    }
    let vehicle = unsafe { game::<EntityToComponent>(base, RESOLVE_ENTITY_ID)(last_id) };
    if vehicle == 0 {
        LAST_SPAWNED_VEH_ID.store(0, Relaxed);
        return Err("Last spawned vehicle no longer exists.".to_owned());
    }
    type WarpSeat = unsafe extern "system" fn(usize, usize, u8, i32);
    unsafe { game::<WarpSeat>(base, WARP_PED_INTO_VEHICLE)(ped, vehicle, 0, 0) };
    Ok("Seated in last spawned vehicle.".to_owned())
}

// ---------------------------------------------------------------------------
// Give Weapons (`CPedWeaponInventory::GiveWeapon` + `SET_CURRENT_PED_WEAPON`)
// ---------------------------------------------------------------------------

/// `CWeaponGiveRequest` passed to `FUN_142ee4c60` (layout verified from `FUN_142d2f810`,
/// `FUN_14296c680`, `FUN_14192da80`, `FUN_142ee4920`, and `FUN_141819a70`).
#[repr(C, align(16))]
struct WeaponGiveRequest {
    bytes: [u8; 0x90],
}

impl WeaponGiveRequest {
    fn new(weapon_hash: u32, ammo_count: i32, equip: bool, to_storage: bool) -> Self {
        let mut req = Self { bytes: [0u8; 0x90] };
        // +0x28: equip_override_flag (`1` uses +0x2c), +0x2c: `1` = equip in hand, `2` = holster/equip on body.
        if to_storage {
            req.bytes[0x81] = 1;
        } else {
            req.bytes[0x28] = 1;
            let equip_mode: u32 = if equip { 1 } else { 2 };
            req.bytes[0x2c..0x30].copy_from_slice(&equip_mode.to_le_bytes());
        }
        // +0x64: base weapon hash (resolved in `DAT_14a922fc0` when preset hash at +0x60 == 0).
        req.bytes[0x64..0x68].copy_from_slice(&weapon_hash.to_le_bytes());
        // +0x70: grant reason hash (`FUN_14296c680`).
        req.bytes[0x70..0x74].copy_from_slice(&GIVE_WEAPON_REASON.to_le_bytes());
        // +0x74: ammo count (`0` for weapons without an inventory ammo item).
        req.bytes[0x74..0x78].copy_from_slice(&ammo_count.to_le_bytes());
        // +0x78: `INVENTORY_AUTO_SLOT` (`0xa1212100`) tells `FUN_141819a70` to resolve the slot via `FUN_142ebdc40`.
        req.bytes[0x78..0x7c].copy_from_slice(&INVENTORY_AUTO_SLOT.to_le_bytes());
        // +0x7c: carry-limit overflow policy (`2` = stow/replace existing slot weapon via `FUN_145d192e0`).
        req.bytes[0x7c..0x80].copy_from_slice(&2u32.to_le_bytes());
        req
    }
}

/// Reads `(ammo_hash, default_clip)` from a `CWeaponMetaEntry*` in `DAT_14a922fc0`.
fn weapon_entry_ammo_info(entry: usize) -> (u32, i32) {
    let weapon_info = peek(entry + 0x28, 8).unwrap_or(0) as usize;
    if weapon_info == 0 {
        return (0, 0);
    }
    let inner = peek(weapon_info + 0x10, 8).unwrap_or(0) as usize;
    let default_clip = if inner != 0 {
        (peek(inner + 0x2f0, 4).unwrap_or(0) as u32 as i32).clamp(0, 500)
    } else {
        0
    };
    let ammo_count = peek(weapon_info + 0x118, 2).unwrap_or(0) as u16;
    let ammo_arr = peek(weapon_info + 0x110, 8).unwrap_or(0) as usize;
    let ammo_hash = if ammo_count > 0 && ammo_arr != 0 {
        let first = peek(ammo_arr, 8).unwrap_or(0) as usize;
        let meta = if first != 0 { peek(first + 0x28, 8).unwrap_or(0) as usize } else { 0 };
        if meta != 0 { peek(meta + 0x20, 4).unwrap_or(0) as u32 } else { 0 }
    } else {
        0
    };
    (ammo_hash, default_clip)
}

/// Checks whether `ammo_hash` is a grantable inventory ammo item (mirrors `FUN_142ebdc10`).
fn is_grantable_ammo_item(base: usize, ammo_hash: u32) -> bool {
    if ammo_hash == 0 {
        return false;
    }
    let item_db = peek(base + ITEM_DATABASE, 8).unwrap_or(0) as usize;
    if item_db == 0 {
        return false;
    }
    type ItemLookup = unsafe extern "system" fn(usize, u32) -> usize;
    // SAFETY: verified at load (`ITEMDB_ITEM_LOOKUP` = `FUN_140b1ed80`).
    let item = unsafe { game::<ItemLookup>(base, ITEMDB_ITEM_LOOKUP)(item_db, ammo_hash) };
    item != 0 && peek(item + 0x18, 1).is_some_and(|flags| (flags & 1) == 0)
}

fn weapon_label_by_hash(hash: u32) -> String {
    feed::weapons()
        .iter()
        .find(|w| w.hash == hash)
        .map(|w| w.name.clone())
        .unwrap_or_else(|| format!("{hash:#010x}"))
}

fn give_weapon(base: usize, ped: usize, hash: u32, equip: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select a weapon first.".to_owned());
    }
    let label = weapon_label_by_hash(hash);
    let ped_id = peek(ped + ENTITY_ID, 4).ok_or("Player ped id unreadable.")? as u32;

    // SAFETY: verified at load (`PED_GET_INVENTORY` = `FUN_1404dd470`).
    let ped_inv = unsafe { game::<EntityToComponent>(base, PED_GET_INVENTORY)(ped_id) };
    if ped_inv == 0 {
        return Err("Player inventory is not ready yet.".to_owned());
    }
    let weapon_inv = ped_inv + 0x190;

    type MetaLookup = unsafe extern "system" fn(u32) -> usize;
    // SAFETY: verified at load (`WEAPON_META_LOOKUP` = `FUN_140081790`).
    let meta_entry = unsafe { game::<MetaLookup>(base, WEAPON_META_LOOKUP)(hash) };
    if meta_entry == 0 {
        return Err(format!("{label} ({hash:#010x}) is not registered in the weapon metadata store."));
    }

    // Compute exact ammo count to grant; pass 0 for melee / non-ammo weapons so `FUN_141819a70` accepts them.
    let (ammo_hash, default_clip) = weapon_entry_ammo_info(meta_entry);
    let ammo_count: i32 = if is_grantable_ammo_item(base, ammo_hash) {
        // SAFETY: verified at load (`PED_WEAPON_MGR` = `FUN_1450ab0d0`, `WEAPON_MAX_AMMO` = `FUN_14149e500`).
        let weapon_mgr = unsafe { game::<EntityToComponent>(base, PED_WEAPON_MGR)(ped_id) };
        let max_ammo = if weapon_mgr != 0 {
            type MaxAmmo = unsafe extern "system" fn(usize, u32, usize) -> u32;
            unsafe { game::<MaxAmmo>(base, WEAPON_MAX_AMMO)(weapon_mgr, ammo_hash, 0) }
        } else {
            0
        };
        if max_ammo > 0 && max_ammo <= 9999 {
            max_ammo as i32
        } else if default_clip > 0 {
            default_clip.saturating_mul(4).clamp(1, 250)
        } else {
            25
        }
    } else {
        0
    };

    let refused_id = peek(base + NO_TRANSACTION, 4).map(|v| v as u32).unwrap_or(0);
    type GiveWeaponFn = unsafe extern "system" fn(usize, *mut u32, *mut WeaponGiveRequest, *const [u8; 0x68]);
    let zero_cb = [0u8; 0x68];

    let mut req = WeaponGiveRequest::new(hash, ammo_count, equip, false);
    let mut tx_id = refused_id;
    // SAFETY: verified at load (`GIVE_WEAPON_TO_INVENTORY` = `FUN_142ee4c60`), matching `FUN_142d2f810`.
    unsafe { game::<GiveWeaponFn>(base, GIVE_WEAPON_TO_INVENTORY)(weapon_inv, &mut tx_id, &mut req, &zero_cb) };

    let mut stored_fallback = false;
    if tx_id == refused_id {
        // Carry slots may be locked/full — retry directly into inventory/storage (`req[0x81] = 1`).
        let mut req_store = WeaponGiveRequest::new(hash, ammo_count, false, true);
        unsafe { game::<GiveWeaponFn>(base, GIVE_WEAPON_TO_INVENTORY)(weapon_inv, &mut tx_id, &mut req_store, &zero_cb) };
        stored_fallback = tx_id != refused_id;
    }

    // If requested, also force-equip in right hand (handles already-owned weapons cleanly).
    if equip {
        type SetCurrentWeapon = unsafe extern "system" fn(usize, u32, u8, u32, u8, u8, i32);
        // SAFETY: verified at load (`SET_CURRENT_PED_WEAPON` = `FUN_144aa2e50`, attach_point 0 = right hand).
        unsafe { game::<SetCurrentWeapon>(base, SET_CURRENT_PED_WEAPON)(ped, hash, 1, 0, 0, 1, 0) };
    }

    tracing::info!(
        weapon = %label,
        hash = format_args!("{hash:#010x}"),
        ammo_hash = format_args!("{ammo_hash:#010x}"),
        ammo_count,
        equip,
        stored_fallback,
        tx_id = format_args!("{tx_id:#x}"),
        refused_id = format_args!("{refused_id:#x}"),
        "title cheats: give weapon"
    );

    if tx_id == refused_id {
        return Err(format!("Game refused {label} (inventory full or weapon restricted right now)."));
    }

    let detail = match (ammo_count > 0, equip, stored_fallback) {
        (true, true, false) => format!("{ammo_count} ammo, equipped"),
        (true, false, false) => format!("{ammo_count} ammo"),
        (true, _, true) => format!("{ammo_count} ammo, added to inventory"),
        (false, true, false) => "equipped".to_owned(),
        (false, false, false) => "added".to_owned(),
        (false, _, true) => "added to inventory".to_owned(),
    };
    Ok(format!("Gave {label} ({detail})."))
}

// ---------------------------------------------------------------------------
// Live Clothing / Outfit Changer
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct ClothingItemId([u32; 3]);

fn current_ped_bucket(base: usize, ped: usize) -> Option<u8> {
    let model_info = peek(ped + 0x20, 8).filter(|&p| p != 0)? as usize;
    let model_hash = peek(model_info + 0x60, 8)?;
    type GetBucket = unsafe extern "system" fn(u64) -> u8;
    Some(unsafe { game::<GetBucket>(base, PED_CLOTHING_BUCKET)(model_hash) } & 1)
}

fn apply_clothing_id_now(base: usize, ped: usize, item_id: &ClothingItemId) -> bool {
    let zero_ok = [0u64; 4];
    let zero_fail = [0u64; 4];
    type EquipFn = unsafe extern "system" fn(usize, *const ClothingItemId, u8, usize, *const [u64; 4], *const [u64; 4]) -> u8;
    // SAFETY: verified `FUN_1419e4e60` (`param_3 = 1` equips immediately on ped).
    unsafe { game::<EquipFn>(base, CLOTHING_EQUIP)(ped, item_id, 1, 0, &zero_ok, &zero_fail) != 0 }
}

fn clothing_label_by_hash(hash: u32, is_outfit: bool) -> String {
    let cat = feed::clothing();
    let list = if is_outfit { &cat.outfits } else { &cat.items };
    list.iter()
        .find(|e| e.hash == hash)
        .or_else(|| cat.outfits.iter().chain(cat.items.iter()).find(|e| e.hash == hash))
        .map(|e| e.name.clone())
        .unwrap_or_else(|| format!("{hash:#010x}"))
}

extern "system" fn on_clothing_streamed(item_id_ptr: *const ClothingItemId) {
    let _ = std::panic::catch_unwind(|| {
        if item_id_ptr.is_null() {
            return;
        }
        let base = BASE.load(Relaxed);
        if base == 0 {
            return;
        }
        let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
        if ped == 0 {
            return;
        }
        let item_id = unsafe { *item_id_ptr };
        let label = clothing_label_by_hash(item_id.0[0], false);
        let ok = apply_clothing_id_now(base, ped, &item_id);
        let outcome = if ok { Outcome::Applied } else { Outcome::Refused };
        let msg = if ok {
            format!("Equipped {label} live on player.")
        } else {
            format!("Streamed {label}, but ped rejected equip (incompatible slot/character).")
        };
        feed::cheat_outcome(Cheat::EquipClothing { hash: item_id.0[0], is_outfit: false }, outcome, msg);
    });
}

extern "system" fn on_clothing_stream_failed(item_id_ptr: *const ClothingItemId) {
    let _ = std::panic::catch_unwind(|| {
        let hash = if item_id_ptr.is_null() { 0 } else { unsafe { (*item_id_ptr).0[0] } };
        let label = clothing_label_by_hash(hash, false);
        feed::cheat_outcome(
            Cheat::EquipClothing { hash, is_outfit: false },
            Outcome::Refused,
            format!("Could not stream clothing asset {label}."),
        );
    });
}

fn equip_clothing(base: usize, ped: usize, hash: u32, is_outfit: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select an outfit or clothing item first.".to_owned());
    }
    let label = clothing_label_by_hash(hash, is_outfit);
    let bucket = current_ped_bucket(base, ped).ok_or("Could not determine current character clothing bucket.")?;
    let mut item_id = ClothingItemId([0; 3]);
    type BuildId = unsafe extern "system" fn(*mut ClothingItemId, u32, u32) -> *mut ClothingItemId;
    // SAFETY: `FUN_141a678a0` builds the 12-byte ClothingItemId for either an outfit or an item.
    unsafe { game::<BuildId>(base, CLOTHING_BUILD_ID)(&mut item_id, hash, u32::from(bucket)) };
    if item_id.0[0] == 0 {
        return Err(format!("{label} is not valid for this character."));
    }

    type IsLoaded = unsafe extern "system" fn(*const ClothingItemId) -> u8;
    let loaded = unsafe { game::<IsLoaded>(base, CLOTHING_IS_LOADED)(&item_id) } != 0;
    if loaded {
        if apply_clothing_id_now(base, ped, &item_id) {
            return Ok(format!("Equipped {label} live."));
        }
        return Err(format!("Game rejected {label} on this ped."));
    }

    // Stream asynchronously and apply immediately on completion.
    let on_ok = Closure {
        data: (&item_id as *const ClothingItemId).cast(),
        invoke: on_clothing_streamed as *const () as usize,
        manage: base + COPY_12_BYTES,
        finish: base + NOTHING,
    };
    let on_fail = Closure {
        data: (&item_id as *const ClothingItemId).cast(),
        invoke: on_clothing_stream_failed as *const () as usize,
        manage: base + COPY_12_BYTES,
        finish: base + NOTHING,
    };
    let mut out_id = ClothingItemId([0; 3]);
    let zero_ctx = [0u64; 2];
    type StreamAsync = unsafe extern "system" fn(*mut ClothingItemId, *const ClothingItemId, u32, *const [u64; 2], *const Closure, *const Closure);
    unsafe { game::<StreamAsync>(base, CLOTHING_STREAM_ASYNC)(&mut out_id, &item_id, 6, &zero_ctx, &on_ok, &on_fail) };
    if out_id.0[0] == 0 {
        return Err(format!("Game could not queue streaming for {label}."));
    }
    Ok(format!("Streaming & equipping {label}..."))
}

fn remove_clothing(base: usize, ped: usize, hash: u32, is_outfit: bool) -> Result<String, String> {
    if hash == 0 {
        return Err("Select an outfit or clothing item to remove.".to_owned());
    }
    let label = clothing_label_by_hash(hash, is_outfit);
    let ped_id = peek(ped + ENTITY_ID, 4).ok_or("Player ped id unreadable.")? as u32;
    if is_outfit {
        type RemoveOutfit = unsafe extern "system" fn(u32, u32);
        unsafe { game::<RemoveOutfit>(base, CLOTHING_REMOVE_OUTFIT)(ped_id, hash) };
        Ok(format!("Removed outfit {label}."))
    } else {
        type RemoveItem = unsafe extern "system" fn(u32, u32, u32);
        unsafe { game::<RemoveItem>(base, CLOTHING_REMOVE_ITEM)(ped_id, hash, 0) };
        Ok(format!("Removed {label}."))
    }
}

// ---------------------------------------------------------------------------
// Live Dynamic Catalog Discovery (Vehicles, Weathers, Wardrobe)
// ---------------------------------------------------------------------------

fn refresh_all_catalogs(base: usize, manual: bool) -> String {
    let veh_count = refresh_vehicle_catalog(base);
    let weap_count = refresh_weapon_catalog(base);
    let weather_count = refresh_weather_catalog(base);
    let (outfit_count, item_count) = refresh_clothing_catalog(base);
    if veh_count > FALLBACK_VEHICLES.len() && weap_count > 0 && weather_count > 0 && (outfit_count > 0 || item_count > 0 || manual) {
        CATALOGS_LOADED.store(true, Relaxed);
        sync_ticking();
    }
    tracing::info!(veh_count, weap_count, weather_count, outfit_count, item_count, "title cheats: refreshed live catalogs");
    format!("Loaded {veh_count} vehicles, {weap_count} weapons, {weather_count} weathers, {outfit_count} outfits, {item_count} clothing items.")
}

/// Resolves the RAGE `eVehicleClass` byte (`*(u8*)(CVehicleModelInfo + 0x3da) & 0x1f`,
/// verified in `FUN_144aac230` = `GET_VEHICLE_CLASS_FROM_NAME`) to a clean category name.
fn vehicle_class_by_id(base: usize, class_id: u8) -> String {
    // First ask the game's own GXT2 table (`VEH_CLASS_0`..`VEH_CLASS_22`).
    let key = format!("VEH_CLASS_{class_id}");
    if let Some(loc) = localized_string(base, joaat(&key)) {
        return loc;
    }
    const CLASS_NAMES: [&str; 23] = [
        "Compacts",
        "Sedans",
        "SUVs",
        "Coupes",
        "Muscle",
        "Sports Classics",
        "Sports",
        "Super",
        "Motorcycles",
        "Off-Road",
        "Industrial",
        "Utility",
        "Vans",
        "Cycles",
        "Boats",
        "Helicopters",
        "Planes",
        "Service",
        "Emergency",
        "Military",
        "Commercial",
        "Trains",
        "Open Wheel",
    ];
    CLASS_NAMES
        .get(usize::from(class_id))
        .map_or_else(|| "Other".to_owned(), |s| (*s).to_owned())
}

fn refresh_vehicle_catalog(base: usize) -> usize {
    let mut localized_out: Vec<VehicleEntry> = Vec::new();
    let mut fallback_out: Vec<VehicleEntry> = Vec::new();
    let store = peek(base + VEHMETA_STORE, 8).unwrap_or(0) as usize;
    let pool_base = peek(base + METADATA_POOL_BASE, 8).unwrap_or(0) as usize;
    let mut store_count = 0usize;
    let mut valid_entries = 0usize;
    let mut registered_entries = 0usize;
    let mut samples: Vec<String> = Vec::new();

    if store != 0 && pool_base != 0 {
        store_count = (peek(store + 0x14, 4).unwrap_or(0) as usize).min(8192);
        let offsets_ptr = peek(store + 0x18, 8).unwrap_or(0) as usize;
        if store_count > 0 && offsets_ptr != 0
            && let Some(raw_offsets) = read(offsets_ptr, store_count * 4)
        {
            type Lookup = unsafe extern "system" fn(u64, *mut u32, u8) -> usize;
            let mut seen = std::collections::HashSet::with_capacity(store_count);
            for chunk in raw_offsets.chunks_exact(4) {
                let off = u32::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                if off == 0 {
                    continue;
                }
                let entry = pool_base.wrapping_add(off);
                let Some(header) = read(entry, 0x48) else { continue };
                if header[0x19] != 1 {
                    continue;
                }
                valid_entries += 1;
                let model_hash = u64::from_le_bytes(header[0x20..0x28].try_into().unwrap_or_default());
                if model_hash == 0 || !seen.insert(model_hash) {
                    continue;
                }
                // Look up `CVehicleModelInfo*` in the live model hash table.
                let mut idx = NO_MODEL;
                let info = unsafe { game::<Lookup>(base, MODEL_LOOKUP)(model_hash, &mut idx, 0) };
                if (idx & NO_MODEL) == NO_MODEL || info == 0 {
                    continue;
                }
                registered_entries += 1;

                // Category/class directly from `CVehicleModelInfo + 0x3da` (`& 0x1f`,
                // verified in `FUN_144aac230`).
                let class_id = peek(info + 0x3da, 1).map_or(0xff, |b| (b as u8) & 0x1f);
                let class_name = vehicle_class_by_id(base, class_id);

                // Display name hash from `CVehicleModelInfo + 0x118` (verified in
                // `FUN_144ab2a70` / `FUN_144ab1440` / HUD `FUN_1456b6940`).
                let info_name_hash = peek(info + 0x118, 4).unwrap_or(0) as u32;
                let info_name = localized_string(base, info_name_hash);

                let meta = u64::from_le_bytes(header[0x10..0x18].try_into().unwrap_or_default()) as usize;
                let (meta_disp, meta_make, meta_b4) = if meta != 0 {
                    let h18 = peek(meta + 0x18, 4).unwrap_or(0) as u32;
                    let h1c = peek(meta + 0x1c, 4).unwrap_or(0) as u32;
                    let hb4 = peek(meta + 0xb4, 4).unwrap_or(0) as u32;
                    (
                        localized_string(base, h18),
                        localized_string(base, h1c),
                        localized_string(base, hb4),
                    )
                } else {
                    (None, None, None)
                };

                let name = info_name
                    .clone()
                    .or_else(|| meta_b4.clone())
                    .or(meta_disp)
                    .or_else(|| localized_string(base, model_hash as u32))
                    .unwrap_or_default();

                // Make / manufacturer: use `meta + 0x1c` if localized, else if `meta + 0xb4`
                // localized to something distinct from the display name (e.g. brand on HUD).
                let make = meta_make
                    .or_else(|| {
                        match (&info_name, &meta_b4) {
                            (Some(n), Some(b)) if !n.eq_ignore_ascii_case(b) && !b.eq_ignore_ascii_case(&class_name) => {
                                Some(b.clone())
                            }
                            _ => None,
                        }
                    })
                    .unwrap_or_default();

                if samples.len() < 5 {
                    samples.push(format!(
                        "{model_hash:#x}: name={name:?} make={make:?} cls_id={class_id}({class_name}) info118={info_name_hash:#x} b4={meta_b4:?}"
                    ));
                }

                if !name.is_empty() {
                    localized_out.push(VehicleEntry {
                        hash: model_hash,
                        name,
                        make,
                        class_name,
                    });
                } else {
                    let label = if !make.is_empty() {
                        format!("{make} ({model_hash:#010x})")
                    } else {
                        format!("Vehicle #{:03} ({model_hash:#010x})", fallback_out.len() + 1)
                    };
                    fallback_out.push(VehicleEntry {
                        hash: model_hash,
                        name: label,
                        make: String::new(),
                        class_name,
                    });
                }
            }
        }
    }

    tracing::info!(
        store = format_args!("{store:#x}"),
        pool_base = format_args!("{pool_base:#x}"),
        store_count,
        valid_entries,
        registered_entries,
        localized = localized_out.len(),
        fallback = fallback_out.len(),
        samples = %samples.join(" | "),
        "title cheats: vehicle metadata scan"
    );

    let mut out = if !localized_out.is_empty() {
        localized_out
    } else if !fallback_out.is_empty() {
        fallback_out
    } else {
        FALLBACK_VEHICLES
            .iter()
            .map(|&(hash, label)| VehicleEntry {
                hash,
                name: label.to_owned(),
                make: String::new(),
                class_name: "Cheat".to_owned(),
            })
            .collect()
    };

    if out.len() > FALLBACK_VEHICLES.len() {
        out.sort_by_key(|a| a.display_label().to_ascii_lowercase());
    }
    let n = out.len();
    feed::publish_vehicles(out);
    n
}

fn resolve_weapon_category_hash(base: usize, item_db: &ItemDbIndex, hash: u32) -> Option<String> {
    if hash == 0 {
        return None;
    }
    item_db
        .display_name(base, hash)
        .or_else(|| localized_string(base, hash))
        .or_else(|| known_weapon_category_label(hash).map(str::to_owned))
}

fn disambiguate_weapon_names(entries: &mut [WeaponEntry]) {
    let mut totals: HashMap<(String, String), usize> = HashMap::new();
    for e in entries.iter() {
        *totals.entry((e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase())).or_insert(0) += 1;
    }
    let mut seen: HashMap<(String, String), usize> = HashMap::new();
    for e in entries.iter_mut() {
        let key = (e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase());
        if totals.get(&key).copied().unwrap_or(0) > 1 {
            let n = seen.entry(key).or_insert(0);
            *n += 1;
            if *n > 1 {
                e.name = format!("{} ({n})", e.name);
            }
        }
    }
}

fn refresh_weapon_catalog(base: usize) -> usize {
    let mut localized_out: Vec<WeaponEntry> = Vec::new();
    let mut fallback_out: Vec<WeaponEntry> = Vec::new();
    let store = peek(base + WEAPONMETA_STORE, 8).unwrap_or(0) as usize;
    let pool_base = peek(base + METADATA_POOL_BASE, 8).unwrap_or(0) as usize;
    let item_db = ItemDbIndex::load(base);
    let catalog = WardrobeCatalogMap::load(base, &item_db, None);

    let mut store_count = 0usize;
    let mut valid_entries = 0usize;
    let mut in_itemdb = 0usize;
    let mut samples: Vec<String> = Vec::new();

    if store != 0 && pool_base != 0 {
        store_count = (peek(store + 0x14, 4).unwrap_or(0) as usize).min(4096);
        let offsets_ptr = peek(store + 0x18, 8).unwrap_or(0) as usize;
        if store_count > 0 && offsets_ptr != 0
            && let Some(raw_offsets) = read(offsets_ptr, store_count * 4)
        {
            let mut seen = HashSet::with_capacity(store_count);
            for chunk in raw_offsets.chunks_exact(4) {
                let off = u32::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                if off == 0 {
                    continue;
                }
                let entry = pool_base.wrapping_add(off);
                let Some(header) = read(entry, 0x30) else { continue };
                if header[0x19] != 1 {
                    continue;
                }
                valid_entries += 1;
                let hash = u32::from_le_bytes(header[0x20..0x24].try_into().unwrap_or_default());
                let weapon_info = u64::from_le_bytes(header[0x28..0x30].try_into().unwrap_or_default()) as usize;
                if hash == 0 || weapon_info == 0 || !seen.insert(hash) {
                    continue;
                }
                // `FUN_141819a70` requires `FUN_140b1ed80(DAT_14abb75a0, hash) != 0`; filtering by
                // `CItemDatabase` cleanly drops non-player vehicle/animal/internal weapon entries.
                let Some(&(item_cat, item_group)) = item_db.item_cats.get(&hash) else {
                    continue;
                };
                in_itemdb += 1;

                let (ammo_hash, _) = weapon_entry_ammo_info(entry);
                let has_ammo = ammo_hash != 0;
                let inner = peek(weapon_info + 0x10, 8).unwrap_or(0) as usize;
                let (winfo_group, equip_slot) = if inner != 0 {
                    (
                        peek(inner + 0x20, 4).unwrap_or(0) as u32,
                        peek(inner + 0x30, 4).unwrap_or(0) as u32 as i32,
                    )
                } else {
                    (0, 0)
                };

                let category = catalog
                    .item_categories
                    .get(&hash)
                    .cloned()
                    .or_else(|| resolve_weapon_category_hash(base, &item_db, item_group))
                    .or_else(|| resolve_weapon_category_hash(base, &item_db, item_cat))
                    .or_else(|| resolve_weapon_category_hash(base, &item_db, winfo_group))
                    .unwrap_or_else(|| match equip_slot {
                        1 => "Sidearms".to_owned(),
                        2 => "Longarms".to_owned(),
                        3 => if has_ammo { "Throwables".to_owned() } else { "Melee".to_owned() },
                        _ => if has_ammo { "Firearms".to_owned() } else { "Other".to_owned() },
                    });

                let loc_name = item_db.display_name(base, hash).or_else(|| localized_string(base, hash));
                if let Some(name) = loc_name {
                    if samples.len() < 6 {
                        samples.push(format!(
                            "{hash:#010x}={name:?}[{category}] (slot={equip_slot} grp={winfo_group:#x} icat={item_cat:#x} igrp={item_group:#x} ammo={ammo_hash:#x})"
                        ));
                    }
                    localized_out.push(WeaponEntry {
                        hash,
                        name,
                        category,
                        has_ammo,
                    });
                } else if fallback_out.len() < 512 {
                    fallback_out.push(WeaponEntry {
                        hash,
                        name: format!("{category} #{:03} ({hash:#010x})", fallback_out.len() + 1),
                        category,
                        has_ammo,
                    });
                }
            }
        }
    }

    let mut out = if !localized_out.is_empty() { localized_out } else { fallback_out };
    out.sort_by(|a, b| {
        a.category
            .to_ascii_lowercase()
            .cmp(&b.category.to_ascii_lowercase())
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.hash.cmp(&b.hash))
    });
    disambiguate_weapon_names(&mut out);

    let cats: std::collections::BTreeSet<&str> = out.iter().map(|w| w.category.as_str()).collect();
    tracing::info!(
        store = format_args!("{store:#x}"),
        store_count,
        valid_entries,
        in_itemdb,
        published = out.len(),
        categories = ?cats,
        samples = %samples.join(" | "),
        "title cheats: weapon metadata scan"
    );

    let n = out.len();
    feed::publish_weapons(out);
    n
}

fn refresh_weather_catalog(base: usize) -> usize {
    let count = (peek(base + WEATHER_COUNT, 4).unwrap_or(0) as usize).min(128);
    let table = peek(base + WEATHER_TABLE, 8).unwrap_or(0) as usize;
    let from = peek(base + WEATHER_FROM, 4).unwrap_or(0) as u32;
    let to = peek(base + WEATHER_TO, 4).unwrap_or(0) as u32;
    let locked = peek(base + WEATHER_LOCKED, 1).unwrap_or(0) != 0;
    let mut entries = Vec::with_capacity(count);
    if count > 0 && table != 0 {
        for i in 0..count {
            let hash = peek(table + i * 0x38, 4).unwrap_or(0) as u32;
            let name = weather_name_from_hash(base, hash, i as u32);
            entries.push(WeatherEntry {
                index: i as u32,
                hash,
                name,
            });
        }
    }
    let n = entries.len();
    feed::publish_weathers(entries, from, to, locked);
    n
}

/// Cached bulk snapshot of `CItemDatabase` (`DAT_14abb75a0`) tables used to resolve
/// localized clothing/outfit display names and item categories in O(1) memory reads.
struct ItemDbIndex {
    /// `item_hash -> (category_hash, group_hash)` from `item_db + 0x58` (stride `0x68`).
    item_cats: std::collections::HashMap<u32, (u32, u32)>,
    /// `bundle_hash -> ui_key` from `item_db + 0x70` (stride `0x20`).
    bundle_ui_keys: std::collections::HashMap<u32, u32>,
    /// `key -> (title_hash, groups_ptr, groups_count)` from `item_db + 0x110` (stride `0x30`).
    item_ui: std::collections::HashMap<u32, (u32, usize, u16)>,
    /// `ui_key -> (title_hash, groups_ptr, groups_count)` from `item_db + 0x128` (stride `0x30`).
    bundle_ui: std::collections::HashMap<u32, (u32, usize, u16)>,
}

impl ItemDbIndex {
    fn load(base: usize) -> Self {
        let mut idx = Self {
            item_cats: std::collections::HashMap::new(),
            bundle_ui_keys: std::collections::HashMap::new(),
            item_ui: std::collections::HashMap::new(),
            bundle_ui: std::collections::HashMap::new(),
        };
        let item_db = peek(base + ITEM_DATABASE, 8).unwrap_or(0) as usize;
        if item_db == 0 {
            return idx;
        }

        let u32_at = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap_or_default());
        let u16_at = |b: &[u8], off: usize| u16::from_le_bytes(b[off..off + 2].try_into().unwrap_or_default());
        let u64_at = |b: &[u8], off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap_or_default());

        // 1. CItemInfo table (`+0x58` ptr, `+0x60` u16 count, stride `0x68`).
        let item_ptr = peek(item_db + 0x58, 8).unwrap_or(0) as usize;
        let item_count = (peek(item_db + 0x60, 2).unwrap_or(0) as usize).min(65535);
        if item_ptr != 0 && item_count > 0
            && let Some(raw) = read(item_ptr, item_count * 0x68)
        {
            idx.item_cats.reserve(item_count);
            for e in raw.chunks_exact(0x68) {
                let key = u32_at(e, 0x00);
                if key != 0 {
                    idx.item_cats.insert(key, (u32_at(e, 0x14), u32_at(e, 0x18)));
                }
            }
        }

        // 2. Bundle -> UI key mapping (`+0x70` ptr, `+0x78` u16 count, stride `0x20`).
        let bundle_ptr = peek(item_db + 0x70, 8).unwrap_or(0) as usize;
        let bundle_count = (peek(item_db + 0x78, 2).unwrap_or(0) as usize).min(65535);
        if bundle_ptr != 0 && bundle_count > 0
            && let Some(raw) = read(bundle_ptr, bundle_count * 0x20)
        {
            idx.bundle_ui_keys.reserve(bundle_count);
            for e in raw.chunks_exact(0x20) {
                let key = u32_at(e, 0x00);
                let ui_key = u32_at(e, 0x08);
                if key != 0 && ui_key != 0 {
                    idx.bundle_ui_keys.insert(key, ui_key);
                }
            }
        }

        // 3. Item UI Data (`+0x110` ptr, `+0x118` u16 count, stride `0x30`).
        let ui_ptr = peek(item_db + 0x110, 8).unwrap_or(0) as usize;
        let ui_count = (peek(item_db + 0x118, 2).unwrap_or(0) as usize).min(65535);
        if ui_ptr != 0 && ui_count > 0
            && let Some(raw) = read(ui_ptr, ui_count * 0x30)
        {
            idx.item_ui.reserve(ui_count);
            for e in raw.chunks_exact(0x30) {
                let key = u32_at(e, 0x00);
                if key != 0 {
                    idx.item_ui.insert(key, (u32_at(e, 0x08), u64_at(e, 0x10) as usize, u16_at(e, 0x18)));
                }
            }
        }

        // 4. Bundle/Group UI Data (`+0x128` ptr, `+0x130` u16 count, stride `0x30`).
        let bui_ptr = peek(item_db + 0x128, 8).unwrap_or(0) as usize;
        let bui_count = (peek(item_db + 0x130, 2).unwrap_or(0) as usize).min(65535);
        if bui_ptr != 0 && bui_count > 0
            && let Some(raw) = read(bui_ptr, bui_count * 0x30)
        {
            idx.bundle_ui.reserve(bui_count);
            for e in raw.chunks_exact(0x30) {
                let key = u32_at(e, 0x00);
                if key != 0 {
                    idx.bundle_ui.insert(key, (u32_at(e, 0x08), u64_at(e, 0x10) as usize, u16_at(e, 0x18)));
                }
            }
        }

        idx
    }

    fn resolve_ui_entry(&self, base: usize, entry: (u32, usize, u16)) -> Option<String> {
        let (title_hash, groups_ptr, groups_count) = entry;
        let mut preferred_hash = 0u32;
        let mut standard_hash = 0u32;
        let mut other_hashes: Vec<u32> = Vec::new();

        let count = usize::from(groups_count).min(32);
        if groups_ptr != 0 && count > 0
            && let Some(raw) = read(groups_ptr, count * 0x18)
        {
            for g in raw.chunks_exact(0x18) {
                let label_type = u32::from_le_bytes(g[0x00..0x04].try_into().unwrap_or_default());
                let hashes_ptr = u64::from_le_bytes(g[0x08..0x10].try_into().unwrap_or_default()) as usize;
                let hash_count = u16::from_le_bytes(g[0x10..0x12].try_into().unwrap_or_default());
                if hashes_ptr == 0 || hash_count == 0 {
                    continue;
                }
                let Some(first_hash) = peek(hashes_ptr, 4).map(|v| v as u32).filter(|&h| h != 0) else {
                    continue;
                };
                if label_type == ITEMDB_LABEL_PREFERRED_NAME {
                    preferred_hash = first_hash;
                    break;
                } else if label_type == ITEMDB_LABEL_NAME && standard_hash == 0 {
                    standard_hash = first_hash;
                } else {
                    other_hashes.push(first_hash);
                }
            }
        }

        // Exact priority verified in `FUN_14369dd00` & `FUN_141a87d70`:
        // 1. Preferred UI name (`0x00dca6e6`)
        // 2. Standard item name (`0x73186832`)
        // 3. Entry's primary title hash (`entry + 0x08`)
        // 4. Any short localized label in remaining groups (avoiding long descriptions).
        for h in [preferred_hash, standard_hash, title_hash] {
            if let Some(s) = localized_string(base, h) {
                return Some(s);
            }
        }
        other_hashes
            .into_iter()
            .filter_map(|h| localized_string(base, h))
            .min_by_key(|s| s.len())
            .filter(|s| s.len() <= 72)
    }

    fn display_name(&self, base: usize, key: u32) -> Option<String> {
        if key == 0 {
            return None;
        }
        if let Some(&entry) = self.item_ui.get(&key)
            && let Some(name) = self.resolve_ui_entry(base, entry)
        {
            return Some(name);
        }
        if let Some(&ui_key) = self.bundle_ui_keys.get(&key)
            && let Some(&entry) = self.bundle_ui.get(&ui_key)
            && let Some(name) = self.resolve_ui_entry(base, entry)
        {
            return Some(name);
        }
        if let Some(&entry) = self.bundle_ui.get(&key)
            && let Some(name) = self.resolve_ui_entry(base, entry)
        {
            return Some(name);
        }
        None
    }
}

/// Walks the game's live `WARDROBE_CATALOG_DB` (`DAT_14abb8e50`, verified in `FUN_142772770` &
/// `FUN_143e9b500`) to map item hashes to their real localized shop/wardrobe categories and
/// identify male-only vs female-only wardrobe entries.
struct WardrobeCatalogMap {
    root_count: usize,
    item_categories: std::collections::HashMap<u32, String>,
    male_items: std::collections::HashSet<u32>,
    female_items: std::collections::HashSet<u32>,
}

impl WardrobeCatalogMap {
    fn load(base: usize, item_db: &ItemDbIndex, is_female: Option<bool>) -> Self {
        let mut map = Self {
            root_count: 0,
            item_categories: std::collections::HashMap::new(),
            male_items: std::collections::HashSet::new(),
            female_items: std::collections::HashSet::new(),
        };
        let cat_db = peek(base + WARDROBE_CATALOG_DB, 8).unwrap_or(0) as usize;
        if cat_db == 0 {
            return map;
        }
        let roots_ptr = peek(cat_db + 0x10, 8).unwrap_or(0) as usize;
        let roots_count = (peek(cat_db + 0x18, 2).unwrap_or(0) as usize).min(2048);
        if roots_ptr == 0 || roots_count == 0 {
            return map;
        }
        let Some(raw_roots) = read(roots_ptr, roots_count * 0x28) else { return map };
        map.root_count = roots_count;

        let u32_at = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap_or_default());
        let u16_at = |b: &[u8], off: usize| u16::from_le_bytes(b[off..off + 2].try_into().unwrap_or_default());
        let u64_at = |b: &[u8], off: usize| u64::from_le_bytes(b[off..off + 8].try_into().unwrap_or_default());

        // Order roots so the active character's wardrobe root is visited first.
        let primary_root = match is_female {
            Some(true) => CATALOG_ROOT_FEMALE,
            Some(false) => CATALOG_ROOT_MALE,
            None => 0,
        };
        let mut order: Vec<usize> = (0..roots_count).collect();
        order.sort_by_key(|&i| {
            let k = u32_at(&raw_roots[i * 0x28..], 0x00);
            if k == primary_root {
                0u8
            } else if k == CATALOG_ROOT_MALE || k == CATALOG_ROOT_FEMALE {
                1u8
            } else {
                2u8
            }
        });

        let mut visited_nodes = std::collections::HashSet::new();
        for i in order {
            let r = &raw_roots[i * 0x28..(i + 1) * 0x28];
            let root_key = u32_at(r, 0x00);
            let children_ptr = u64_at(r, 0x08) as usize;
            let children_count = usize::from(u16_at(r, 0x10)).min(512);
            let items_ptr = u64_at(r, 0x18) as usize;
            let items_count = usize::from(u16_at(r, 0x20)).min(4096);
            let root_label = resolve_category_hash(base, item_db, root_key);

            Self::record_items(
                items_ptr,
                items_count,
                root_key,
                root_label.as_deref(),
                &mut map.item_categories,
                &mut map.male_items,
                &mut map.female_items,
            );
            if children_ptr != 0 && children_count > 0
                && let Some(raw_children) = read(children_ptr, children_count * 8)
            {
                for chunk in raw_children.chunks_exact(8) {
                    let node_ptr = u64::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                    Self::walk_node(
                        base,
                        item_db,
                        node_ptr,
                        root_key,
                        root_label.as_deref(),
                        0,
                        &mut visited_nodes,
                        &mut map.item_categories,
                        &mut map.male_items,
                        &mut map.female_items,
                    );
                }
            }
        }
        map
    }

    fn record_items(
        items_ptr: usize,
        items_count: usize,
        root_key: u32,
        category: Option<&str>,
        item_categories: &mut std::collections::HashMap<u32, String>,
        male_items: &mut std::collections::HashSet<u32>,
        female_items: &mut std::collections::HashSet<u32>,
    ) {
        if items_ptr == 0 || items_count == 0 {
            return;
        }
        let Some(raw) = read(items_ptr, items_count * 0x18) else { return };
        for chunk in raw.chunks_exact(0x18) {
            let item_hash = u32::from_le_bytes(chunk[0..4].try_into().unwrap_or_default());
            if item_hash == 0 {
                continue;
            }
            if root_key == CATALOG_ROOT_MALE {
                male_items.insert(item_hash);
            } else if root_key == CATALOG_ROOT_FEMALE {
                female_items.insert(item_hash);
            }
            if let Some(cat) = category {
                item_categories.entry(item_hash).or_insert_with(|| cat.to_owned());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_node(
        base: usize,
        item_db: &ItemDbIndex,
        node_ptr: usize,
        root_key: u32,
        parent_label: Option<&str>,
        depth: usize,
        visited: &mut std::collections::HashSet<usize>,
        item_categories: &mut std::collections::HashMap<u32, String>,
        male_items: &mut std::collections::HashSet<u32>,
        female_items: &mut std::collections::HashSet<u32>,
    ) {
        if node_ptr == 0 || depth > 8 || !visited.insert(node_ptr) {
            return;
        }
        let Some(hdr) = read(node_ptr, 0x34) else { return };
        let u32_at = |off: usize| u32::from_le_bytes(hdr[off..off + 4].try_into().unwrap_or_default());
        let u16_at = |off: usize| u16::from_le_bytes(hdr[off..off + 2].try_into().unwrap_or_default());
        let u64_at = |off: usize| u64::from_le_bytes(hdr[off..off + 8].try_into().unwrap_or_default());

        let node_key = u32_at(0x00);
        let label_a = u32_at(0x04);
        let label_b = u32_at(0x08);
        let label_c = u32_at(0x0c);

        // Prefer localized category title for this node; fall back to parent category label.
        let own_label = resolve_category_hash(base, item_db, node_key)
            .or_else(|| localized_string(base, label_a))
            .or_else(|| localized_string(base, label_b))
            .or_else(|| localized_string(base, label_c));
        let eff_label = own_label.as_deref().or(parent_label);

        let items_ptr = u64_at(0x28) as usize;
        let items_count = usize::from(u16_at(0x30)).min(4096);
        Self::record_items(items_ptr, items_count, root_key, eff_label, item_categories, male_items, female_items);

        let sub_ptr = u64_at(0x18) as usize;
        let sub_count = usize::from(u16_at(0x20)).min(512);
        if sub_ptr != 0 && sub_count > 0
            && let Some(raw_sub) = read(sub_ptr, sub_count * 8)
        {
            for chunk in raw_sub.chunks_exact(8) {
                let child = u64::from_le_bytes(chunk.try_into().unwrap_or_default()) as usize;
                Self::walk_node(
                    base,
                    item_db,
                    child,
                    root_key,
                    eff_label,
                    depth + 1,
                    visited,
                    item_categories,
                    male_items,
                    female_items,
                );
            }
        }
    }
}

fn resolve_category_hash(base: usize, item_db: &ItemDbIndex, hash: u32) -> Option<String> {
    if hash == 0 {
        return None;
    }
    item_db
        .display_name(base, hash)
        .or_else(|| localized_string(base, hash))
        .or_else(|| known_clothing_category_label(hash).map(str::to_owned))
}

fn current_ped_is_female(base: usize, ped: usize) -> Option<bool> {
    let ped_id = peek(ped + ENTITY_ID, 4)? as u32;
    type GetComp12 = unsafe extern "system" fn(u32) -> usize;
    // SAFETY: verified `ECS_GetComponentSlot12` (`0x144e59150`); bit 3 of `+0x2b` is female flag
    // (verified in `FUN_142772770` & `FUN_142f7fc30`).
    let comp = unsafe { game::<GetComp12>(base, PED_GENDER_COMPONENT)(ped_id) };
    if comp == 0 {
        return None;
    }
    peek(comp + 0x2b, 1).map(|b| (b & 8) != 0)
}

/// Appends `(2)`, `(3)`, ... only when multiple entries share the exact same `(category, name)`.
fn disambiguate_clothing_names(entries: &mut [ClothingEntry]) {
    let mut totals: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
    for e in entries.iter() {
        *totals.entry((e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase())).or_insert(0) += 1;
    }
    let mut seen: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
    for e in entries.iter_mut() {
        let key = (e.category.to_ascii_lowercase(), e.name.to_ascii_lowercase());
        if totals.get(&key).copied().unwrap_or(0) > 1 {
            let n = seen.entry(key).or_insert(0);
            *n += 1;
            if *n > 1 {
                e.name = format!("{} ({n})", e.name);
            }
        }
    }
}

fn refresh_clothing_catalog(base: usize) -> (usize, usize) {
    let ped = peek(base + PLAYER_PED, 8).unwrap_or(0) as usize;
    if ped == 0 {
        return (0, 0);
    }
    let model_hash = peek(ped + 0x20, 8)
        .filter(|&mi| mi != 0)
        .and_then(|mi| peek(mi as usize + 0x60, 8))
        .unwrap_or(0);
    let Some(bucket) = current_ped_bucket(base, ped) else { return (0, 0) };
    let is_female = current_ped_is_female(base, ped);
    LAST_PED_MODEL_HASH.store(model_hash, Relaxed);

    let item_db = ItemDbIndex::load(base);
    let catalog = WardrobeCatalogMap::load(base, &item_db, is_female);

    let filter_opposite_gender = |hash: u32| -> bool {
        match is_female {
            Some(false) => !catalog.male_items.is_empty() && catalog.female_items.contains(&hash) && !catalog.male_items.contains(&hash),
            Some(true) => !catalog.female_items.is_empty() && catalog.male_items.contains(&hash) && !catalog.female_items.contains(&hash),
            None => false,
        }
    };

    // 1. Outfits (`OUTFIT_STORE[bucket]`, stride `0x50`).
    let mut localized_outfits = Vec::new();
    let mut fallback_outfits = Vec::new();
    let mut outfit_samples: Vec<String> = Vec::new();
    let mut total_outfits = 0usize;
    let outfit_root = peek(base + OUTFIT_STORE, 8).unwrap_or(0) as usize;
    if outfit_root != 0 {
        let store = outfit_root + usize::from(bucket) * 0x30;
        let count = (peek(store + 0x0c, 4).unwrap_or(0) as usize).min(32768);
        let arr = peek(store + 0x10, 8).unwrap_or(0) as usize;
        if count > 0 && arr != 0
            && let Some(raw) = read(arr, count * 0x50)
        {
            total_outfits = count;
            let mut seen = std::collections::HashSet::with_capacity(count);
            for chunk in raw.chunks_exact(0x50) {
                let hash = u32::from_le_bytes(chunk[0..4].try_into().unwrap_or_default());
                if hash == 0 || !seen.insert(hash) || filter_opposite_gender(hash) {
                    continue;
                }
                let loc_name = item_db.display_name(base, hash).or_else(|| localized_string(base, hash));
                let category = catalog
                    .item_categories
                    .get(&hash)
                    .cloned()
                    .unwrap_or_else(|| "Outfits".to_owned());
                if let Some(name) = loc_name {
                    if outfit_samples.len() < 5 {
                        outfit_samples.push(format!("{hash:#010x}={name:?}[{category}]"));
                    }
                    localized_outfits.push(ClothingEntry {
                        hash,
                        name,
                        category,
                        category_hash: 0,
                        is_outfit: true,
                    });
                } else if fallback_outfits.len() < 2048 {
                    fallback_outfits.push(ClothingEntry {
                        hash,
                        name: format!("Outfit #{:03} ({hash:#010x})", fallback_outfits.len() + 1),
                        category,
                        category_hash: 0,
                        is_outfit: true,
                    });
                }
            }
        }
    }

    // 2. Individual Clothing Items (`CLOTHING_STORE[bucket]`, stride `0x58`).
    let mut localized_items = Vec::new();
    let mut fallback_items = Vec::new();
    let mut item_samples: Vec<String> = Vec::new();
    let mut total_items = 0usize;
    let item_root = peek(base + CLOTHING_STORE, 8).unwrap_or(0) as usize;
    if item_root != 0 {
        let store = item_root + usize::from(bucket) * 0x30;
        let count = (peek(store + 0x0c, 4).unwrap_or(0) as usize).min(65536);
        let arr = peek(store + 0x10, 8).unwrap_or(0) as usize;
        if count > 0 && arr != 0
            && let Some(raw) = read(arr, count * 0x58)
        {
            total_items = count;
            // First pass: index `hash -> (parent_hash, raw_cat_hash)` so we can walk up
            // `parent_hash` whenever `entry + 0x18 == 0` (matching `FUN_143e4ada0`).
            let mut hierarchy: std::collections::HashMap<u32, (u32, u32)> = std::collections::HashMap::with_capacity(count);
            let mut ordered_hashes: Vec<u32> = Vec::with_capacity(count);
            for chunk in raw.chunks_exact(0x58) {
                let hash = u32::from_le_bytes(chunk[0x00..0x04].try_into().unwrap_or_default());
                if hash == 0 {
                    continue;
                }
                let parent = u32::from_le_bytes(chunk[0x04..0x08].try_into().unwrap_or_default());
                let raw_cat = u32::from_le_bytes(chunk[0x18..0x1c].try_into().unwrap_or_default());
                if hierarchy.insert(hash, (parent, raw_cat)).is_none() {
                    ordered_hashes.push(hash);
                }
            }

            let resolve_inherited_cat = |start: u32| -> u32 {
                let mut cur = start;
                for _ in 0..16 {
                    let Some(&(parent, cat)) = hierarchy.get(&cur) else { break };
                    if cat != 0 {
                        return cat;
                    }
                    if parent == 0 || parent == cur {
                        break;
                    }
                    cur = parent;
                }
                0
            };

            for hash in ordered_hashes {
                if filter_opposite_gender(hash) {
                    continue;
                }
                let inherited_cat = resolve_inherited_cat(hash);
                let (item_info_cat, item_info_group) = item_db.item_cats.get(&hash).copied().unwrap_or((0, 0));

                // Category priority:
                // 1. Live Wardrobe / Shop Catalog tree (`WARDROBE_CATALOG_DB`)
                // 2. Inherited `CLOTHING_STORE` category hash (`FUN_143e4ada0`) via UI Data / GXT2 / table
                // 3. `CItemInfo` category & group hashes (`item_db + 0x58`) via UI Data / GXT2 / table
                let category = catalog
                    .item_categories
                    .get(&hash)
                    .cloned()
                    .or_else(|| resolve_category_hash(base, &item_db, inherited_cat))
                    .or_else(|| resolve_category_hash(base, &item_db, item_info_cat))
                    .or_else(|| resolve_category_hash(base, &item_db, item_info_group))
                    .unwrap_or_else(|| {
                        if inherited_cat != 0 {
                            format!("Slot {inherited_cat:#010x}")
                        } else {
                            "Other".to_owned()
                        }
                    });

                let loc_name = item_db.display_name(base, hash).or_else(|| localized_string(base, hash));
                if let Some(name) = loc_name {
                    if item_samples.len() < 5 {
                        item_samples.push(format!(
                            "{hash:#010x}={name:?}[{category}] (cat={inherited_cat:#x} icat={item_info_cat:#x})"
                        ));
                    }
                    localized_items.push(ClothingEntry {
                        hash,
                        name,
                        category,
                        category_hash: inherited_cat,
                        is_outfit: false,
                    });
                } else if fallback_items.len() < 4000 {
                    fallback_items.push(ClothingEntry {
                        hash,
                        name: format!("{category} #{:03} ({hash:#010x})", fallback_items.len() + 1),
                        category,
                        category_hash: inherited_cat,
                        is_outfit: false,
                    });
                }
            }
        }
    }

    tracing::info!(
        bucket,
        ?is_female,
        item_db_items = item_db.item_cats.len(),
        item_db_ui = item_db.item_ui.len(),
        item_db_bundle_ui = item_db.bundle_ui.len(),
        catalog_roots = catalog.root_count,
        catalog_mapped = catalog.item_categories.len(),
        catalog_male = catalog.male_items.len(),
        catalog_female = catalog.female_items.len(),
        total_outfits,
        localized_outfits = localized_outfits.len(),
        total_items,
        localized_items = localized_items.len(),
        outfit_samples = %outfit_samples.join(" | "),
        item_samples = %item_samples.join(" | "),
        "title cheats: clothing metadata scan"
    );

    let mut outfits = if !localized_outfits.is_empty() { localized_outfits } else { fallback_outfits };
    let mut items = if !localized_items.is_empty() { localized_items } else { fallback_items };

    outfits.sort_by(|a, b| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()).then_with(|| a.hash.cmp(&b.hash)));
    items.sort_by(|a, b| {
        a.category
            .to_ascii_lowercase()
            .cmp(&b.category.to_ascii_lowercase())
            .then_with(|| a.name.to_ascii_lowercase().cmp(&b.name.to_ascii_lowercase()))
            .then_with(|| a.hash.cmp(&b.hash))
    });
    disambiguate_clothing_names(&mut outfits);
    disambiguate_clothing_names(&mut items);

    let cat_set: std::collections::BTreeSet<String> = items.iter().map(|e| e.category.clone()).collect();
    let categories: Vec<String> = cat_set.into_iter().collect();
    let o_len = outfits.len();
    let i_len = items.len();
    let character_label = match (bucket, is_female) {
        (0, Some(false)) => "Jason".to_owned(),
        (0, Some(true)) => "Lucia".to_owned(),
        _ => format!("Character Slot {}", bucket + 1),
    };
    feed::publish_clothing(ClothingCatalog {
        bucket,
        character_label,
        outfits,
        items,
        categories,
    });
    (o_len, i_len)
}

// ---------------------------------------------------------------------------
// Cash Reward Path
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CashPackage {
    id: u32,
    amount: i64,
    area: u32,
}

fn cash_packages(base: usize) -> Vec<CashPackage> {
    let Some(table) = peek(base + REWARD_PACKAGES, 8).filter(|t| *t != 0) else { return Vec::new() };
    let table = table as usize;
    let (Some(entries), Some(count)) = (peek(table + 0x18, 8), peek(table + 0x20, 2)) else { return Vec::new() };
    let Some(all) = read(entries as usize, count as usize * 0x70) else { return Vec::new() };
    let u16_at = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let mut out = Vec::new();
    for entry in all.chunks_exact(0x70) {
        let id = u32::from_le_bytes(entry[..4].try_into().unwrap_or_default());
        let package = &entry[8..];
        if u16_at(package, 0x20) != 1 || u16_at(package, 0x30) != 0 || u16_at(package, 0x40) != 0 || u16_at(package, 0x50) != 0 {
            continue;
        }
        let outputs = u64::from_le_bytes(package[0x18..0x20].try_into().unwrap_or_default()) as usize;
        let Some(output) = (outputs != 0).then(|| read(outputs, 0x30)).flatten() else { continue };
        let word = |at: usize| u32::from_le_bytes(output[at..at + 4].try_into().unwrap_or_default());
        let amount = word(8) as i32;
        if word(0) == CASH_ITEM && amount > 0 && word(0xc) == 0 && word(0x14) == 0 {
            out.push(CashPackage { id, amount: i64::from(amount), area: word(4) });
        }
    }
    out
}

fn pick_cash_package(packages: &[CashPackage]) -> Option<(CashPackage, i64)> {
    let best = packages
        .iter()
        .filter(|p| p.amount <= CASH_TARGET)
        .max_by_key(|p| (p.amount, std::cmp::Reverse(p.id)))
        .or_else(|| packages.iter().min_by_key(|p| (p.amount, p.id)))?;
    let times = ((CASH_TARGET + best.amount - 1) / best.amount).clamp(1, CASH_MAX_GRANTS);
    Some((*best, times))
}

fn dollars(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    format!("{}${out}", if n < 0 { "-" } else { "" })
}

#[repr(C)]
struct RewardRequest {
    vtable: usize,
    zero: u64,
    reason: u32,
    flag: u8,
    pad: [u8; 3],
    package: u32,
    rest: [u32; 9],
}

fn add_cash(base: usize) -> Result<String, String> {
    type Inventory = unsafe extern "system" fn() -> usize;
    type InventoryId = unsafe extern "system" fn(usize) -> u32;
    type CashIn = unsafe extern "system" fn(u32, u32) -> i64;
    type Grant = unsafe extern "system" fn(usize, *mut u32, *const RewardRequest, *mut u8);
    let inventory = unsafe { game::<Inventory>(base, PLAYER_INVENTORY)() };
    if inventory == 0 {
        return Err("The player has no inventory yet.".to_owned());
    }
    let id_fn = peek(inventory, 8).and_then(|vtable| peek(vtable as usize + 8, 8)).filter(|f| *f != 0).ok_or("Inventory unreadable.")?;
    let inventory_id = unsafe { std::mem::transmute::<usize, InventoryId>(id_fn as usize)(inventory) };
    let Some((package, times)) = pick_cash_package(&cash_packages(base)) else {
        return Err("No cash-only reward package available right now.".to_owned());
    };
    let mut areas = CASH_AREAS.to_vec();
    if package.area != 0 && !areas.contains(&package.area) {
        areas.push(package.area);
    }
    let cash = || areas.iter().map(|area| unsafe { game::<CashIn>(base, CASH_IN)(inventory_id, *area) }).sum::<i64>();
    let before = cash();
    let refused_id = peek(base + NO_TRANSACTION, 4).map(|v| v as u32);
    let request = RewardRequest {
        vtable: base + REWARD_REQUEST,
        zero: 0,
        reason: REWARD_REASON,
        flag: 0,
        pad: [0; 3],
        package: package.id,
        rest: [0; 9],
    };
    let mut taken = 0;
    for _ in 0..times {
        let mut transaction = 0u32;
        let mut flags = 0u8;
        unsafe { game::<Grant>(base, GRANT_REWARD)(inventory, &mut transaction, &request, &mut flags) };
        if Some(transaction) != refused_id {
            taken += 1;
        }
    }
    let after = cash();
    match (taken, after - before) {
        (0, _) => Err(format!("The game refused the cash grant (cash stays {}).", dollars(before))),
        (_, 0) => Ok(format!("Granted {taken}x {} (updates next tick).", dollars(package.amount))),
        (_, gained) => Ok(format!("Cash {} -> {} (+{}).", dollars(before), dollars(after), dollars(gained))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    #[test]
    fn the_checks_are_bytes() {
        for c in &CHECKS {
            assert!(!c.hex.is_empty() && c.hex.len() % 2 == 0, "{}", c.what);
            assert_eq!(bytes(c.hex).len() * 2, c.hex.len(), "{}", c.what);
        }
        for cheat in Cheat::ALL {
            for n in ALWAYS.iter().chain(needs(cheat)) {
                assert!(CHECKS.iter().any(|c| c.what == *n), "{n}");
            }
        }
        let target = |at: usize, disp_at: usize, next: usize| {
            let b = bytes(CHECKS.iter().find(|c| c.at == at).unwrap().hex);
            let disp = i32::from_le_bytes(b[disp_at..disp_at + 4].try_into().unwrap());
            (at + next).wrapping_add_signed(disp as isize)
        };
        assert_eq!(target(0x301_19a0, 7, 11), PLAYER_PED);
        assert_eq!(target(0x301_19e0, 10, 14), PLAYER_PED);
        assert_eq!(target(0x301_1a91, 3, 7), PLAYER_VEHICLE);
        assert_eq!(target(RUN_IN_PHASE, 0xe, 0x12), 0x6e0_8b2c);
        assert_eq!(target(NEXT_WEATHER, 0xe9, 0xed), WEATHER_FROM);
        assert_eq!(target(NEXT_WEATHER, 0xf8, 0xfc), WEATHER_TO);
        // Immediate weather setter globals
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 8, 12), WEATHER_COUNT);
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 61, 65), WEATHER_FROM);
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 67, 71), WEATHER_TO);
        assert_eq!(target(WEATHER_SET_IMMEDIATE, 89, 93), WEATHER_LOCKED);
        // Weather table lookup globals
        assert_eq!(target(WEATHER_FIND_BY_HASH, 42, 46), WEATHER_COUNT);
        assert_eq!(target(WEATHER_FIND_BY_HASH, 59, 63), WEATHER_TABLE);
        // Clock & pause global
        assert_eq!(target(ADVANCE_CLOCK, 0x29, 0x2d), CLOCK_TIME);
        assert_eq!(target(CLOCK_UPDATE, 0x9c, 0xa1), CLOCK_PAUSED);
        // Vehicle metadata store & pool base
        assert_eq!(target(VEHMETA_CHECK_SPAWNABLE, 4, 8), VEHMETA_STORE);
        assert_eq!(target(VEHMETA_CHECK_SPAWNABLE, 61, 65), METADATA_POOL_BASE);
        // Outfit, clothing, ItemDatabase & Wardrobe Catalog stores
        assert_eq!(target(OUTFIT_STORE_GET, 13, 17), OUTFIT_STORE);
        assert_eq!(target(CLOTHING_STORE_GET, 26, 30), CLOTHING_STORE);
        assert_eq!(target(ITEMDB_UI_LOOKUP, 0x2e, 0x32), ITEM_DATABASE);
        assert_eq!(target(CATALOG_GET_CATEGORIES, 0x13, 0x17), WARDROBE_CATALOG_DB);
        // Spawner pool & player
        assert_eq!(target(SPAWN_VEHICLE_CHEAT, 0x62, 0x66), SPAWN_POOL);
        assert_eq!(target(SPAWN_VEHICLE_CHEAT, 0x99, 0x9d), PLAYER_PED);
        // Inventory & rewards
        assert_eq!(target(PLAYER_INVENTORY, 3, 7), PLAYER_PED);
        assert_eq!(target(GRANT_REWARD, 0x53, 0x57), NO_TRANSACTION);
        assert_eq!(target(0x1bd_fab0, 0x3c, 0x40), REWARD_REQUEST);
        assert_eq!(target(0x332_fe45, 0xf, 0x13), REWARD_REQUEST);
        assert_eq!(target(0x332_fe45, 3, 7), REWARD_PACKAGES);
        assert_eq!(target(0x1ce_8d10, 0x6d, 0x71), REWARD_PACKAGES);
        assert_eq!(std::mem::size_of::<RewardRequest>(), 0x40);
        assert_eq!(std::mem::offset_of!(RewardRequest, package), 0x18);
        assert_eq!(std::mem::size_of::<ClothingItemId>(), 12);
        assert_eq!(std::mem::size_of::<VehicleSpawnDesc>(), 0x740);
        // Weapon metadata store (`FUN_140081790` reads `DAT_14a922fc0` at +0x15..+0x1c)
        assert_eq!(target(WEAPON_META_LOOKUP, 0x18, 0x1c), WEAPONMETA_STORE);
        assert_eq!(std::mem::size_of::<WeaponGiveRequest>(), 0x90);
    }

    #[test]
    fn joaat_matches_known_rage_hashes() {
        // Known RAGE case-insensitive JOAAT32 vectors.
        assert_eq!(joaat("EXTRASUNNY"), joaat("extrasunny"));
        assert_eq!(joaat("CLEAR"), 0x36a83d84);
        assert_eq!(joaat("RAIN"), 0x54a69840);
        assert_eq!(joaat("THUNDER"), 0xb677829f);
        assert_eq!(joaat("OVERCAST"), 0xbb898d2d);
    }

    #[test]
    fn gxt_cleaning_and_disambiguation() {
        assert_eq!(clean_gxt_text("~w~Vice ~h~Shirt~s~"), Some("Vice Shirt".to_owned()));
        assert_eq!(clean_gxt_text("Line1~n~Line2"), Some("Line1 Line2".to_owned()));
        assert_eq!(clean_gxt_text("NULL"), None);
        assert_eq!(clean_gxt_text("   "), None);

        let mut list = vec![
            ClothingEntry { hash: 1, name: "White Tee".into(), category: "Tops".into(), category_hash: 0, is_outfit: false },
            ClothingEntry { hash: 2, name: "White Tee".into(), category: "Tops".into(), category_hash: 0, is_outfit: false },
            ClothingEntry { hash: 3, name: "Blue Jeans".into(), category: "Pants".into(), category_hash: 0, is_outfit: false },
        ];
        disambiguate_clothing_names(&mut list);
        assert_eq!(list[0].name, "White Tee");
        assert_eq!(list[1].name, "White Tee (2)");
        assert_eq!(list[2].name, "Blue Jeans");

        let mut weapons = vec![
            WeaponEntry { hash: 1, name: "Pistol".into(), category: "Pistols".into(), has_ammo: true },
            WeaponEntry { hash: 2, name: "Pistol".into(), category: "Pistols".into(), has_ammo: true },
            WeaponEntry { hash: 3, name: "Knife".into(), category: "Melee".into(), has_ammo: false },
        ];
        disambiguate_weapon_names(&mut weapons);
        assert_eq!(weapons[0].name, "Pistol");
        assert_eq!(weapons[1].name, "Pistol (2)");
        assert_eq!(weapons[2].name, "Knife");
        assert_eq!(known_weapon_category_label(joaat("GROUP_PISTOL")), Some("Pistols"));
        assert_eq!(known_weapon_category_label(joaat("GROUP_SHOTGUN")), Some("Shotguns"));
        assert_eq!(known_weapon_category_label(joaat("GROUP_MELEE")), Some("Melee"));
    }

    #[test]
    fn dollars_have_separators() {
        assert_eq!(dollars(0), "$0");
        assert_eq!(dollars(999), "$999");
        assert_eq!(dollars(100_000), "$100,000");
        assert_eq!(dollars(-1_234_567), "-$1,234,567");
    }

    #[test]
    fn the_cash_package_is_the_largest_up_to_the_target() {
        let p = |id, amount| CashPackage { id, amount, area: 0 };
        assert_eq!(pick_cash_package(&[]), None);
        assert_eq!(pick_cash_package(&[p(1, 500), p(2, 5000), p(3, 250_000)]), Some((p(2, 5000), 20)));
        assert_eq!(pick_cash_package(&[p(1, 100)]), Some((p(1, 100), 20)));
        assert_eq!(pick_cash_package(&[p(1, 30_000)]), Some((p(1, 30_000), 4)));
        assert_eq!(pick_cash_package(&[p(3, 250_000), p(4, 150_000)]), Some((p(4, 150_000), 1)));
    }

    struct Fake {
        base: usize,
    }

    impl Fake {
        fn new() -> Fake {
            let base = unsafe { VirtualAlloc(std::ptr::null(), SPAWN_POOL + 0x1000, MEM_RESERVE, PAGE_READWRITE) } as usize;
            assert_ne!(base, 0);
            Fake { base }
        }

        fn write(&self, at: usize, bytes: &[u8]) {
            let start = (self.base + at) & !0xfff;
            let end = (self.base + at + bytes.len() + 0xfff) & !0xfff;
            unsafe {
                assert!(!VirtualAlloc(start as *const _, end - start, MEM_COMMIT, PAGE_EXECUTE_READWRITE).is_null());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.base + at) as *mut u8, bytes.len());
            }
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_cheat_is_offered_only_on_the_expected_code() {
        let fake = Fake::new();
        assert!(verify(fake.base).iter().all(|(_, a)| a.is_err()));
        for c in &CHECKS {
            fake.write(c.at, &bytes(c.hex));
        }
        assert!(verify(fake.base).iter().all(|(_, a)| a.is_ok()));
        fake.write(NEXT_WEATHER + 3, &[0x90]);
        let allowed = verify(fake.base);
        for (cheat, a) in &allowed {
            if *cheat == Cheat::NextWeather {
                assert!(a.as_ref().unwrap_err().contains("next weather"));
            } else {
                assert!(a.is_ok(), "{cheat:?}");
            }
        }
        let n = bytes(CHECKS[0].hex).len();
        let code = unsafe { std::slice::from_raw_parts_mut((fake.base + RUN_IN_PHASE) as *mut u8, n) };
        assert_eq!(victory_loader::redirect_code(code, fake.base + RUN_IN_PHASE, 12).unwrap(), 2);
        assert_ne!(code, &bytes(CHECKS[0].hex)[..]);
        let next_w = CHECKS.iter().find(|c| c.at == NEXT_WEATHER).unwrap();
        fake.write(NEXT_WEATHER + 3, &bytes(&next_w.hex[6..8]));
        assert!(verify(fake.base).iter().all(|(_, a)| a.is_ok()));
        fake.write(RUN_IN_PHASE + 0xc, &[0x90]);
        assert!(verify(fake.base).iter().all(|(_, a)| a.as_ref().is_err_and(|w| w.contains("task queue"))));
    }

    #[test]
    fn a_thread_has_the_games_queues_by_the_redirected_block() {
        let mut queues = [0usize; 8];
        let mut block = vec![0u8; 0x1408];
        let mut tls = [0usize; 16];
        block[8] = 1;
        block[0x1400..0x1408].copy_from_slice(&(queues.as_ptr() as usize).to_le_bytes());
        tls[12] = block.as_ptr() as usize;
        assert!(!block_has_queues(tls.as_ptr() as usize, 12, None));
        queues[PHASE as usize] = 0x1234;
        assert!(block_has_queues(std::hint::black_box(tls.as_ptr() as usize), 12, None));
        assert!(!block_has_queues(tls.as_ptr() as usize, 0, None));
        block[8] = 0;
        assert!(!block_has_queues(std::hint::black_box(tls.as_ptr() as usize), 12, None));
        std::hint::black_box((&mut queues, &mut tls));
    }

    #[test]
    fn a_queued_cheat_runs_the_games_function_and_reads_back() {
        let fake = Fake::new();
        let b = fake.base;
        fake.write(RUN_IN_PHASE, &[0x48, 0x8b, 0x0a, 0xff, 0x62, 0x08]);
        // Fake weather step + empty weather table for refresh
        let mut step = vec![0x48, 0xb8];
        step.extend(((b + WEATHER_FROM) as u64).to_le_bytes());
        step.extend([0xc7, 0x00, 7, 0, 0, 0, 0xc7, 0x40, 0x04, 8, 0, 0, 0, 0xc3]);
        fake.write(NEXT_WEATHER, &step);
        fake.write(WEATHER_FROM, &[3, 0, 0, 0, 3, 0, 0, 0]);
        fake.write(WEATHER_COUNT, &[0, 0, 0, 0]);
        fake.write(WEATHER_TABLE, &[0; 8]);
        fake.write(WEATHER_LOCKED, &[0]);
        BASE.store(b, Relaxed);
        queue(b, Cheat::NextWeather);
        assert_eq!(feed::last_cheat_outcome(Cheat::NextWeather), Some((Outcome::Applied, "Weather 3/3 -> 7/8.".to_owned())));

        // Clock
        let mut advance = vec![0x48, 0xb8];
        advance.extend(((b + CLOCK_TIME) as u64).to_le_bytes());
        advance.extend([0x89, 0x08, 0xc7, 0x40, 0x04, 0, 0, 0, 0, 0xc3]);
        fake.write(ADVANCE_CLOCK, &advance);
        fake.write(CLOCK_TIME, &[14, 0, 0, 0, 37, 0, 0, 0]);
        queue(b, Cheat::SetHour(21));
        assert_eq!(feed::last_cheat_outcome(Cheat::SetHour(0)), Some((Outcome::Applied, "Clock 14:37 -> 21:00.".to_owned())));

        // Freeze time
        fake.write(CLOCK_PAUSED, &[0]);
        queue(b, Cheat::FreezeTime(true));
        assert_eq!(peek(b + CLOCK_PAUSED, 1), Some(1));
        queue(b, Cheat::FreezeTime(false));
        assert_eq!(peek(b + CLOCK_PAUSED, 1), Some(0));

        // No player yet
        fake.write(PLAYER_PED, &[0; 8]);
        queue(b, Cheat::ClearWanted);
        assert_eq!(feed::last_cheat_outcome(Cheat::ClearWanted).map(|d| d.0), Some(Outcome::Refused));
    }

    #[test]
    fn obfuscated_infinite_ammo_round_trips_for_all_keys() {
        for key in 0u8..=255 {
            let enc_on = encode_obfuscated_inf_ammo(key, true);
            assert!(decode_obfuscated_inf_ammo(key, enc_on), "key={key:#x} on");
            let enc_off = encode_obfuscated_inf_ammo(key, false);
            assert!(!decode_obfuscated_inf_ammo(key, enc_off), "key={key:#x} off");
            // Verify `b & 1 == 0` when ON so `FUN_1414f2070` skips the vtable+0xa8 call.
            let c = key.rotate_left(1);
            let b_on = (enc_on ^ c).rotate_left(4).rotate_left(u32::from((c & 3) + 5));
            assert_eq!(b_on & 1, 0, "key={key:#x} b_on={b_on:#x}");
        }
    }

    #[test]
    fn gravity_jump_height_scaling_preserves_launch_speed_in_low_and_zero_g() {
        assert_eq!(gravity_jump_height_scale(-9.8), 1.0);
        assert_eq!(gravity_jump_height_scale(-19.6), 1.0);
        assert!((gravity_jump_height_scale(-1.62) - (9.8 / 1.62)).abs() < 1e-3);
        assert_eq!(gravity_jump_height_scale(0.0), 120.0);
        assert_eq!(gravity_jump_height_scale(9.8), 8.0);
    }
}
