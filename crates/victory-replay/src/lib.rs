//! Offline D3D12 frame-capture replay, per-draw timing, divergence analysis,
//! and pass experiments (extracted from `victory-gpu::replay`).
//!
//! Frame recording and wire serialization stay in `victory_gpu::replay`
//! (`record`, `wire`, `snap`, `gpu`, `pso`, `states`). This crate consumes
//! those captures to replay, inspect, diff, and experiment on them.

#![cfg(windows)]

pub mod edit;
pub mod play;

pub use victory_gpu::replay::{gpu, pso, record, snap, states, wire};
