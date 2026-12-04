//! One frame's D3D12 work recorded to disk (`record`, `hook`, `snap`, `wire`,
//! `pso`, `states`, `gpu`). Offline playback, timing, divergence analysis, and
//! pass experiments live in the `victory-replay` crate.

pub mod gpu;
mod hook;
pub mod pso;
pub mod record;
pub mod snap;
pub mod states;
pub mod wire;

/// Minimal helpers from `victory-gpu` re-exported for the `victory-replay` crate.
pub mod support {
    pub use crate::ambient::{
        CELLS_AT, DEPTH, POINTS_GROUPS, PROBE_AT, REFLECT_DEPTH, ReflectTarget, Role, SCALE_AT,
        SKY_BYTES, SKY_PROBE, TITLE_AT, ambient_pipelines, reflect_pipelines, reflect_words_gated,
        role,
    };
    pub use crate::capture::png;
    pub use crate::descriptor::host::move_raw;
    pub use crate::host::awake;
    pub use crate::host::rec::more as rec_more;
    pub use crate::indirect::{batch, batch_for, batch_shaped_for};
    pub use crate::resource::element;
}
