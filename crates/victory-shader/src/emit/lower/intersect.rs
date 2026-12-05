//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (two for a 128-byte box node).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): a triangle miss
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use victory_dxil::bitcode::{Cast, Tag};
use crate::bvh;
use crate::resource::BvhNodes;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the copy's raw view, the byte in it, the node's title
    /// address, whether its page had a copy, and the copy's number.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V, copy: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        if let Fields::Image { cache, .. } = &inst.fields
            && cache.glc
            && super::super::rt_native()
        {
            return self.bvh_query(inst, b, i);
        }
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        // Operand VGPRs in order: the node pointer (two dwords in the
        // 64-bit form), the ray's extent, origin, direction and inverse
        // direction.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != if wide { 12 } else { 11 } {
            return Err("a ray-tracing node test's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(regs.len());
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let pointer = x[0];
        let pointer_high = wide.then(|| x[1]);
        let f: Vec<V> = x[1 + usize::from(wide)..]
            .iter()
            .map(|&v| self.as_float(v))
            .collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let c = self.cur;
        if super::super::hw_rt() {
            // With `VICTORY_HW_RT=1` the title's builder is ours and never
            // runs: the console's structures are never written, and a loop
            // left unlifted that walked them would read memory nobody filled.
            // A box enters no child, anything else is missed; nothing is read
            // (Darner 75441c1 `bvh_miss`).
            let none = self.s.m.i32(bvh::NONE);
            let (k4, k6) = (self.s.m.i32(4), self.s.m.i32(6));
            let pair = self.s.m.bin(c, Bin::And, pointer, k6);
            let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
            let far = self.s.m.f32(f32::INFINITY.to_bits());
            let one = self.s.m.f32(1.0f32.to_bits());
            let zero = self.s.m.i32(0);
            let far = self.as_int(far);
            let one = self.as_int(one);
            let triangle = [far, one, zero, zero];
            for k in 0..4 {
                let r = self.s.m.select(c, is_box, none, triangle[k]);
                self.write(inst, Reg::V(dst + k as u8), r, guard);
            }
            return Ok(());
        }
        let resource_node = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                Some(NodeAt::Buffer { handle, byte })
            }
            BvhNodes::Memory { .. } => None,
        };
        let memory_words = match nodes {
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                let hw_op = super::host_hw_bvh();
                if hw_op != 0 {
                    let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                    let ray_bits = &x[1 + usize::from(wide)..];
                    let results = self.bvh_hw(
                        low, high, pointer, ray_bits, &ray, sort, guard, hw_op,
                    );
                    for (k, &r) in results.iter().enumerate() {
                        self.write(inst, Reg::V(dst + k as u8), r, guard);
                    }
                    return Ok(());
                }
                Some(words)
            }
            BvhNodes::Resource => None,
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let valid = self.s.m.cmp(head, pred::IULT, kind, k6);
        let (valid_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(valid, valid_block, join));
        self.cur = valid_block;
        // Directory lookup runs inside both the lane guard and `kind < 6`, so
        // finished/inactive lanes and kind 6/7 misses never touch the directory
        // or widen the non-uniform descriptor waterfall.
        let at = match (resource_node, memory_words) {
            (Some(node), None) => node,
            (None, Some(words)) => {
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the box/triangle branch:
                // a node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                self.bvh_memory(low, high, None)
            }
            _ => unreachable!(),
        };
        // `VICTORY_RT_SHORTCUT`: at the root of the top level the host
        // mirrors, a ray its mirror does not hit at all gets no children.
        let none = self.s.m.i32(0xffff_ffff);
        let shortcut = match at {
            NodeAt::Memory { low, high, .. } if !cfg!(test) && super::super::rt_shortcut() => {
                Some(self.bvh_shortcut(low, high, kind, &ray, k4, join))
            }
            _ => None,
        };
        let card = match at {
            NodeAt::Memory { byte, mapped, copy, .. } if !cfg!(test) && super::super::bvh_hardware() => {
                let from = self.cur;
                let one = self.s.m.i32(1);
                let pooled = self.s.m.cmp(from, pred::EQ, copy, one);
                let mut pooled = self.s.m.bin(from, Bin::And, pooled, mapped);
                if let Some(boxes) = super::super::bvh_hardware_kind() {
                    let is_box = self.s.m.cmp(from, pred::IUGE, kind, k4);
                    let wanted = if boxes {
                        is_box
                    } else {
                        let yes = self.s.m.bool(true);
                        self.s.m.bin(from, Bin::Xor, is_box, yes)
                    };
                    pooled = self.s.m.bin(from, Bin::And, pooled, wanted);
                }
                let (card_block, emulated) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(from, Term::CondBr(pooled, card_block, emulated));
                self.cur = card_block;
                let result = self.bvh_card(byte, kind, &x[1 + usize::from(wide)..], sort);
                let card_end = self.cur;
                self.s.m.terminate(card_end, Term::Br(join));
                self.cur = emulated;
                Some((result, card_end))
            }
            _ => None,
        };
        // Both box nodes (kinds 4, 5) and triangle nodes (kinds 0..=3) consume
        // bytes 0..63 (one 64-byte cache line): load all 16 dwords once before
        // diverging on `is_box` so mixed box+triangle waves coalesce their node
        // fetch and triangle leaves never stall on a dependent `id -> vertex`
        // load or re-enter the non-uniform descriptor waterfall.
        let first_all = self.bvh_node_words(at, None, 0, 16);
        let branch_block = self.cur;
        let is_box = self.s.m.cmp(branch_block, pred::IUGE, kind, k4);
        let (box_block, triangle_block) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(branch_block, Term::CondBr(is_box, box_block, triangle_block));
        self.cur = box_block;
        let boxes = self.bvh_boxes(at, &first_all, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        let triangle = self.bvh_triangle(&first_all, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): not known
        // what the console returns; the title's programs do not read it.
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            let mut incoming = vec![
                (boxes[k], box_end),
                (triangle[k], triangle_end),
                (other[k], head),
            ];
            if let Some((result, card_end)) = card {
                incoming.push((result[k], card_end));
            }
            if let Some(from) = shortcut {
                incoming.push((none, from));
            }
            self.s.m.set_phi(phi, incoming);
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// `VICTORY_RT_SHORTCUT` (`crate::emit::rt_shortcut`): when the node at
    /// `low`/`high` is a box node and the root of the top level the host
    /// mirrors (its title address is user data [`USER_RT_TLAS`]; the root's
    /// pointer is the structure's dword 12, relative to it), the host's ray
    /// query on the mirror ([`SLOT_RT_SCENE`]) is asked whether the ray hits
    /// anything between 0 and its extent. Returns the block that goes to
    /// `join` when it does not (the caller gives the root's test no
    /// children there); the code goes on in `self.cur` otherwise.
    ///
    /// [`USER_RT_TLAS`]: crate::emit::USER_RT_TLAS
    /// [`SLOT_RT_SCENE`]: crate::emit::SLOT_RT_SCENE
    fn bvh_shortcut(&mut self, low: V, high: V, kind: V, ray: &Ray, k4: V, join: usize) -> usize {
        use crate::emit::{SLOT_RT_SCENE, USER_RT_TLAS};
        let tl = self.host_word(crate::RootType::Other(USER_RT_TLAS), 0, 0);
        let th = self.host_word(crate::RootType::Other(USER_RT_TLAS + 1), 0, 0);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let any = self.s.m.bin(c, Bin::Or, tl, th);
        let set = self.s.m.cmp(c, pred::NE, any, zero);
        let same = self.s.m.cmp(c, pred::EQ, high, th);
        let delta = self.s.m.bin(c, Bin::Sub, low, tl);
        let range = self.s.m.i32(64 << 20);
        let near = self.s.m.cmp(c, pred::IULT, delta, range);
        let is_box = self.s.m.cmp(c, pred::IUGE, kind, k4);
        let a = self.s.m.bin(c, Bin::And, set, same);
        let b = self.s.m.bin(c, Bin::And, near, is_box);
        let candidate = self.s.m.bin(c, Bin::And, a, b);
        let (check, query, after) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(candidate, check, after));
        // The root's pointer, from the structure's header.
        self.cur = check;
        let header = self.bvh_memory(tl, th, None);
        let words = self.bvh_node_words(header, None, 48, 1);
        let c2 = self.cur;
        let (mask, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
        let root = self.s.m.bin(c2, Bin::And, words[0], mask);
        let root = self.s.m.bin(c2, Bin::Shl, root, k3);
        let root = self.s.m.bin(c2, Bin::Add, tl, root);
        let is_root = self.s.m.cmp(c2, pred::EQ, root, low);
        self.s.m.terminate(c2, Term::CondBr(is_root, query, after));
        // The host's ray query: any triangle, opaque or not, ends it.
        self.cur = query;
        let q = self.s.ray_query();
        let scene = self.s.root_scene_handle(SLOT_RT_SCENE);
        let (flags, everything, tmin) = (self.s.m.i32(0), self.s.m.i32(0xff), self.s.m.f32(0));
        let void = self.s.t.void;
        let args = [
            q,
            scene,
            flags,
            everything,
            ray.origin[0],
            ray.origin[1],
            ray.origin[2],
            tmin,
            ray.direction[0],
            ray.direction[1],
            ray.direction[2],
            ray.extent,
        ];
        self.s.op(query, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        let i1 = self.s.t.i1;
        self.s.op(query, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q]);
        let i32t = self.s.t.i32;
        // CommittedStatus: 0 nothing committed.
        let status = self.s.op(query, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 184, &[q]);
        let missed = self.s.m.cmp(query, pred::EQ, status, zero);
        if super::super::rt_shortcut_count() {
            // Counts: dword 0 every query, dword 1 the rays that hit nothing.
            let h = self.s.root_uav_handle(crate::emit::SLOT_RT_COUNTS);
            let (iu, one, four) = (self.s.m.undef(i32t), self.s.m.i32(1), self.s.m.i32(4));
            let miss_one = self.s.m.select(query, missed, one, zero);
            self.s.op(query, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, zero, iu, iu, one]);
            self.s.op(query, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, four, iu, iu, miss_one]);
        }
        self.s.m.terminate(query, Term::Br(after));
        self.cur = after;
        let no = self.s.m.bool(false);
        let miss = self.s.m.phi(after, i1);
        self.s.m.set_phi(miss, vec![(no, c), (no, c2), (missed, query)]);
        let go_on = self.s.m.new_block();
        self.s.m.terminate(after, Term::CondBr(miss, join, go_on));
        self.cur = go_on;
        after
    }

    /// The host ray query's marker (`crate::rtpatch`, `VICTORY_RT_NATIVE`):
    /// `image_bvh64_intersect_ray` with `glc`, addresses `[tmin, -, tmax,
    /// origin x3, direction x3, -, -, -]` (other markers: what they read),
    /// resource words (the top level's address as the program holds it: low
    /// dword, high byte; ray flags; instance mask). Its `dim` field, which the
    /// node test does not use, says what it does:
    ///
    /// - 0: one DXR ray query on the host's mirror of that top level (the
    ///   scene slot whose title address it is: user data `USER_RT_TLAS +
    ///   2 k`), first hit, every triangle opaque. Result dword 0: 0 nothing,
    ///   1 a triangle, `0xFFFFFFFF` no mirror of that top level; dword 1: the
    ///   hit distance.
    /// - 1 to 6: a closest-hit walk driven by the program
    ///   ([`Self::bvh_start`] and on): the query's traversal, its non-opaque
    ///   candidates handed to the program's own code for them, those it
    ///   takes committed.
    /// - 7: the check against the program's own walk ([`Self::bvh_verify`]).
    fn bvh_query(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        use crate::emit::{SLOT_RT_SCENES, USER_RT_TLAS};
        let Fields::Image { data, addr, rsrc, dim, .. } = &inst.fields else { unreachable!() };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        if regs.len() != 12 {
            return Err("a host ray query's operands");
        }
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a host ray query's result");
        };
        let Operand::Scalar { code, .. } = *rsrc else {
            return Err("a host ray query's top level not in SGPRs");
        };
        let guard = self.guard(b, i)?;
        let mut x = Vec::with_capacity(12);
        for &r in &regs {
            let v = inst.read(Reg::V(r)).ok_or("an unread operand")?;
            x.push(self.i32_of(v)?);
        }
        let mut w = Vec::with_capacity(4);
        for k in 0..4u8 {
            let v = inst.read(Reg::S(code + k)).ok_or("an unread operand")?;
            w.push(self.i32_of(v)?);
        }
        let mode = *dim;
        // The scenes' title addresses, in the entry's user data.
        let scenes: Vec<(V, V)> = if mode <= 1 {
            (0..SLOT_RT_SCENES.len() as u32)
                .map(|k| {
                    (
                        self.host_word(crate::RootType::Other(USER_RT_TLAS + 2 * k), 0, 0),
                        self.host_word(crate::RootType::Other(USER_RT_TLAS + 2 * k + 1), 0, 0),
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        let gate = self.begin_guarded(guard);
        let results = match mode {
            0 => self.bvh_first(&x, &w, &scenes),
            1 => self.bvh_start(&x, &w, &scenes),
            2 => self.bvh_proceed(),
            3 => self.bvh_candidate(x[0]),
            4 => self.bvh_take(x[0]),
            5 => self.bvh_committed_hit(),
            6 => self.bvh_committed(),
            _ if dst == crate::rtpatch::FIRST_CHECKED => self.bvh_verify_first(&x),
            _ => self.bvh_verify(&x, &w),
        };
        let zero = self.s.m.i32(0);
        let pairs: Vec<(V, V)> = results.iter().map(|&r| (r, zero)).collect();
        let results = self.end_guarded(gate, &pairs);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), r, guard);
        }
        Ok(())
    }

    /// The scene tests of a marker: for the scene slot whose title address
    /// the resource words name, a block (left open) that started `q` on it
    /// with the marker's ray and ray flags; the block (left open) for no
    /// such slot.
    fn bvh_trace(&mut self, q: V, x: &[V], w: &[V], scenes: &[(V, V)]) -> (Vec<usize>, usize) {
        use crate::emit::SLOT_RT_SCENES;
        let tmin = self.as_float(x[0]);
        let tmax = self.as_float(x[2]);
        let origin: Vec<V> = x[3..6].iter().map(|&v| self.as_float(v)).collect();
        let direction: Vec<V> = x[6..9].iter().map(|&v| self.as_float(v)).collect();
        let c = self.cur;
        let (zero, mask8) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let mask = self.s.m.bin(c, Bin::And, w[3], mask8);
        let void = self.s.t.void;
        let mut traced = Vec::new();
        for (k, &(lo, hi)) in scenes.iter().enumerate() {
            let c = self.cur;
            let same_lo = self.s.m.cmp(c, pred::EQ, w[0], lo);
            let same_hi = self.s.m.cmp(c, pred::EQ, w[1], hi);
            let any = self.s.m.bin(c, Bin::Or, lo, hi);
            let set = self.s.m.cmp(c, pred::NE, any, zero);
            let a = self.s.m.bin(c, Bin::And, same_lo, same_hi);
            let this = self.s.m.bin(c, Bin::And, a, set);
            let (trace, next) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(c, Term::CondBr(this, trace, next));
            let scene = self.s.root_scene_handle(SLOT_RT_SCENES[k]);
            let args = [q, scene, w[2], mask, origin[0], origin[1], origin[2], tmin, direction[0], direction[1], direction[2], tmax];
            self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
            traced.push(trace);
            self.cur = next;
        }
        (traced, self.cur)
    }

    /// First hit, every triangle opaque (mode 0).
    fn bvh_first(&mut self, x: &[V], w: &[V], scenes: &[(V, V)]) -> [V; 4] {
        let q = self.s.ray_query();
        let (traced, none_block) = self.bvh_trace(q, x, w, scenes);
        let join = self.s.m.new_block();
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let zero = self.s.m.i32(0);
        let mut incoming_status = Vec::new();
        let mut incoming_t = Vec::new();
        for trace in traced {
            self.s.op(trace, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q]);
            let status = self.s.op(trace, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 184, &[q]);
            let t = self.s.op(trace, "rayQuery_StateScalar.f32", Attr::NoUnwind, f32t, 200, &[q]);
            let t = self.s.m.cast(trace, super::Cast::Bitcast, t, i32t);
            self.s.m.terminate(trace, Term::Br(join));
            incoming_status.push((status, trace));
            incoming_t.push((t, trace));
        }
        // No mirror of that top level: the program's own walk.
        let none = self.s.m.i32(0xffff_ffff);
        self.count_fallback(none_block);
        self.s.m.terminate(none_block, Term::Br(join));
        incoming_status.push((none, none_block));
        incoming_t.push((zero, none_block));
        self.cur = join;
        let status = self.s.m.phi(join, i32t);
        self.s.m.set_phi(status, incoming_status);
        let t = self.s.m.phi(join, i32t);
        self.s.m.set_phi(t, incoming_t);
        [status, t, zero, zero]
    }

    /// In block `b` (a lane with no mirror of its top level, which goes on
    /// to the program's own walk): one more in [`crate::emit::FALLBACK_BYTE`] of
    /// `SLOT_RT_COUNTS` (the old path still running; ideally none).
    fn count_fallback(&mut self, b: usize) {
        let h = self.s.root_uav_handle(crate::emit::SLOT_RT_COUNTS);
        let i32t = self.s.t.i32;
        let (iu, zero, one, at) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(crate::emit::FALLBACK_BYTE));
        self.s.op(b, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, one]);
    }

    /// The closest-hit query object: opaque triangles committed by the
    /// traversal, non-opaque ones handed out as candidates, procedural
    /// primitives skipped.
    fn closest_query(&mut self) -> V {
        self.s.ray_query_with(0x200)
    }

    /// `f`'s dwords where `cond` holds, else zeros (the query's accessors
    /// read only where they are defined).
    fn bvh_when(&mut self, cond: V, f: impl FnOnce(&mut Self) -> [V; 4]) -> [V; 4] {
        let (yes, join) = (self.s.m.new_block(), self.s.m.new_block());
        let head = self.cur;
        self.s.m.terminate(head, Term::CondBr(cond, yes, join));
        self.cur = yes;
        let values = f(self);
        let end = self.cur;
        self.s.m.terminate(end, Term::Br(join));
        self.cur = join;
        let (zero, i32t) = (self.s.m.i32(0), self.s.t.i32);
        values.map(|v| {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(phi, vec![(v, end), (zero, head)]);
            phi
        })
    }

    /// Mode 1: starts the closest-hit query on the mirror of the top level
    /// (ray flags from resource word 2). Dword 0: 0, or `0xFFFFFFFF` with no
    /// mirror of that top level.
    fn bvh_start(&mut self, x: &[V], w: &[V], scenes: &[(V, V)]) -> [V; 4] {
        let q = self.closest_query();
        let (traced, none_block) = self.bvh_trace(q, x, w, scenes);
        let join = self.s.m.new_block();
        let (zero, none) = (self.s.m.i32(0), self.s.m.i32(0xffff_ffff));
        let mut incoming = Vec::new();
        for trace in traced {
            self.s.m.terminate(trace, Term::Br(join));
            incoming.push((zero, trace));
        }
        self.count_fallback(none_block);
        self.s.m.terminate(none_block, Term::Br(join));
        incoming.push((none, none_block));
        self.cur = join;
        let status = self.s.m.phi(join, self.s.t.i32);
        self.s.m.set_phi(status, incoming);
        [status, zero, zero, zero]
    }

    /// Mode 2: the traversal on to its next non-opaque candidate. Dword 0: 1
    /// a candidate (then its distance and barycentrics, the weights of the
    /// leaf's second and third corners: the console's I and J), 0 done.
    fn bvh_proceed(&mut self) -> [V; 4] {
        let q = self.closest_query();
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let more = self.s.op(c, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q]);
        self.bvh_when(more, |this| {
            let f32t = this.s.t.f32;
            let c = this.cur;
            let t = this.s.op(c, "rayQuery_StateScalar.f32", Attr::NoUnwind, f32t, 199, &[q]);
            let (c0, c1) = (this.s.m.i8(0), this.s.m.i8(1));
            let u = this.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, 193, &[q, c0]);
            let v = this.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, 193, &[q, c1]);
            let one = this.s.m.i32(1);
            let bits = |f: V, this: &mut Self| this.s.m.cast(c, super::Cast::Bitcast, f, i32t);
            [one, bits(t, this), bits(u, this), bits(v, this)]
        })
    }

    /// The console values of a hit from the query's accessors: hit kind
    /// (0xFE front, 0xFF back), leaf pointer (the bottom level's leaves at
    /// `InstanceID << 3` bytes, two triangles a leaf: host primitive `p` is
    /// leaf `p >> 1`, triangle `p & 1`, a pointer in 8-byte units), the
    /// instance node's pointer (the host instance's
    /// `InstanceContributionToHitGroupIndex`). The host copies are made so
    /// (`victory-gpu` `rtmirror.rs`). `ops`: front face, instance id,
    /// primitive, contribution.
    fn bvh_console_values(&mut self, ops: [u32; 4]) -> [V; 4] {
        let q = self.closest_query();
        let c = self.cur;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::NoUnwind, i1, ops[0], &[q]);
        let id = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, ops[1], &[q]);
        let p = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, ops[2], &[q]);
        let instance = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, ops[3], &[q]);
        let (zero, one, three) = (self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(3));
        let (fe, ff) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        let kind = self.s.m.select(c, front, fe, ff);
        let leaf = self.s.m.bin(c, Bin::LShr, p, one);
        let leaf = self.s.m.bin(c, Bin::Shl, leaf, three);
        let leaf = self.s.m.bin(c, Bin::Add, id, leaf);
        let triangle = self.s.m.bin(c, Bin::And, p, one);
        let leaf = self.s.m.bin(c, Bin::Or, leaf, triangle);
        [kind, leaf, instance, zero]
    }

    /// Mode 3: the candidate's console values (where address 0, the mode 2
    /// status, is 1): hit kind, leaf pointer, instance pointer.
    fn bvh_candidate(&mut self, status: V) -> [V; 4] {
        let c = self.cur;
        let one = self.s.m.i32(1);
        let is = self.s.m.cmp(c, pred::EQ, status, one);
        self.bvh_when(is, |this| this.bvh_console_values([191, 202, 204, 214]))
    }

    /// Mode 4: the candidate committed where address 0 is not 0 (the
    /// program's own code took it).
    fn bvh_take(&mut self, take: V) -> [V; 4] {
        let q = self.closest_query();
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let yes = self.s.m.cmp(c, pred::NE, take, zero);
        self.bvh_when(yes, |this| {
            let (c, void) = (this.cur, this.s.t.void);
            this.s.op(c, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[q]);
            [zero; 4]
        })
    }

    /// Mode 5: the committed hit: dword 0 1 a triangle, 0 nothing; its
    /// distance and barycentrics.
    fn bvh_committed_hit(&mut self) -> [V; 4] {
        let q = self.closest_query();
        let i32t = self.s.t.i32;
        let c = self.cur;
        let status = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 184, &[q]);
        let zero = self.s.m.i32(0);
        let hit = self.s.m.cmp(c, pred::NE, status, zero);
        self.bvh_when(hit, |this| {
            let f32t = this.s.t.f32;
            let c = this.cur;
            let t = this.s.op(c, "rayQuery_StateScalar.f32", Attr::NoUnwind, f32t, 200, &[q]);
            let (c0, c1) = (this.s.m.i8(0), this.s.m.i8(1));
            let u = this.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, 194, &[q, c0]);
            let v = this.s.op(c, "rayQuery_StateVector.f32", Attr::NoUnwind, f32t, 194, &[q, c1]);
            let one = this.s.m.i32(1);
            let bits = |f: V, this: &mut Self| this.s.m.cast(c, super::Cast::Bitcast, f, i32t);
            [one, bits(t, this), bits(u, this), bits(v, this)]
        })
    }

    /// Mode 6: the committed hit's console values (zeros with none).
    fn bvh_committed(&mut self) -> [V; 4] {
        let q = self.closest_query();
        let i32t = self.s.t.i32;
        let c = self.cur;
        let status = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 184, &[q]);
        let zero = self.s.m.i32(0);
        let hit = self.s.m.cmp(c, pred::NE, status, zero);
        self.bvh_when(hit, |this| this.bvh_console_values([192, 208, 210, 215]))
    }

    /// Mode 7, the check (`VICTORY_RT_NATIVE_VERIFY`), after the program's
    /// own walk ran from the same start: its results (addresses 0-6:
    /// distance, I, J, hit kind, leaf pointer, instance pointer, abort flag)
    /// against the host query's committed hit, where the mode 1 status
    /// (address 7) says the query ran. Counts in `SLOT_RT_COUNTS` dwords
    /// (`victory-gpu` `rtmirror.rs` says them): 1 rays; 2 host hits, 3 of
    /// them non-opaque; 4 walk hits; 5 the host nothing where the walk hit,
    /// 6 the reverse; both a hit and the walk's instance (7), leaf (8), hit
    /// kind (9), distance (10), barycentrics (11) other than the host's, the
    /// barycentrics swapped (12), only the triangle bit other (13); 14
    /// aborted walks; 15 both a hit on a non-opaque triangle and the leaves
    /// other; 20 mismatches, 21-33 the first one.
    fn bvh_verify(&mut self, x: &[V], w: &[V]) -> [V; 4] {
        let i32t = self.s.t.i32;
        let zero = self.s.m.i32(0);
        let minus = self.s.m.i32(0xffff_ffff);
        let status = x[7];
        let c = self.cur;
        let traced = self.s.m.cmp(c, pred::EQ, status, zero);
        let (yes, after) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, yes, after));
        self.cur = yes;
        let q = self.closest_query();
        let c = self.cur;
        let committed = self.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 184, &[q]);
        let ours_hit = self.s.m.cmp(c, pred::NE, committed, zero);
        let [hit_one, t_bits, u_bits, v_bits] = self.bvh_committed_hit();
        let [kind, leaf, instance, _] = self.bvh_committed();
        let geometry = self.bvh_when(ours_hit, |this| {
            let c = this.cur;
            let g = this.s.op(c, "rayQuery_StateScalar.i32", Attr::NoUnwind, i32t, 209, &[q]);
            [g, g, g, g]
        })[0];
        let _ = hit_one;
        let c = self.cur;
        let h = self.s.root_uav_handle(crate::emit::SLOT_RT_COUNTS);
        let iu = self.s.m.undef(i32t);
        let one = self.s.m.i32(1);
        let t = self.as_float(t_bits);
        let u = self.as_float(u_bits);
        let v = self.as_float(v_bits);
        let (ct, ci, cj) = (self.as_float(x[0]), self.as_float(x[1]), self.as_float(x[2]));
        let c_hit = self.s.m.cmp(c, pred::NE, x[5], zero);
        let c_miss = self.s.m.cmp(c, pred::EQ, x[5], zero);
        let yes_b = self.s.m.bool(true);
        let ours_miss = self.s.m.bin(c, Bin::Xor, ours_hit, yes_b);
        let non_opaque = self.s.m.cmp(c, pred::EQ, geometry, one);
        let ours_non_opaque = self.s.m.bin(c, Bin::And, ours_hit, non_opaque);
        let both = self.s.m.bin(c, Bin::And, ours_hit, c_hit);
        let other_instance = self.s.m.cmp(c, pred::NE, instance, x[5]);
        let other_leaf = self.s.m.cmp(c, pred::NE, leaf, x[4]);
        let other_kind = self.s.m.cmp(c, pred::NE, kind, x[3]);
        let dt = self.s.m.bin(c, Bin::Sub, ct, t);
        let dt = self.unary(6, dt);
        let at_t = self.unary(6, t);
        let small = self.s.m.f32(0x38D1_B717); // 1e-4
        let tol = self.s.m.bin(c, Bin::Mul, at_t, small);
        let tol = self.s.m.bin(c, Bin::Add, tol, small);
        let t_bad = self.s.m.cmp(c, pred::UGT, dt, tol);
        let close = self.s.m.f32(0x3A83_126F); // 1e-3
        let far = |a: V, b: V, this: &mut Self| {
            let d = this.s.m.bin(c, Bin::Sub, a, b);
            let d = this.unary(6, d);
            this.s.m.cmp(c, pred::UGT, d, close)
        };
        let i_bad = far(ci, u, self);
        let j_bad = far(cj, v, self);
        let ij_bad = self.s.m.bin(c, Bin::Or, i_bad, j_bad);
        let si_bad = far(ci, v, self);
        let sj_bad = far(cj, u, self);
        let swapped_bad = self.s.m.bin(c, Bin::Or, si_bad, sj_bad);
        let leaf_other_triangle = self.s.m.bin(c, Bin::Xor, leaf, one);
        let triangle_only = self.s.m.cmp(c, pred::EQ, leaf_other_triangle, x[4]);
        let aborted = self.s.m.cmp(c, pred::EQ, x[6], minus);
        let and = |a: V, b: V, this: &mut Self| this.s.m.bin(c, Bin::And, a, b);
        let miss_hit = and(ours_miss, c_hit, self);
        let hit_miss = and(ours_hit, c_miss, self);
        let b_inst = and(both, other_instance, self);
        let b_leaf = and(both, other_leaf, self);
        let b_kind = and(both, other_kind, self);
        let b_t = and(both, t_bad, self);
        let b_ij = and(both, ij_bad, self);
        let not_swapped_bad = self.s.m.bin(c, Bin::Xor, swapped_bad, yes_b);
        let b_swapped = and(b_ij, not_swapped_bad, self);
        let b_leaf_tri = and(b_leaf, triangle_only, self);
        let b_non_opaque_leaf = and(b_leaf, ours_non_opaque, self);
        let counts = [
            (1u32, yes_b),
            (2, ours_hit),
            (3, ours_non_opaque),
            (4, c_hit),
            (5, miss_hit),
            (6, hit_miss),
            (7, b_inst),
            (8, b_leaf),
            (9, b_kind),
            (10, b_t),
            (11, b_ij),
            (12, b_swapped),
            (13, b_leaf_tri),
            (14, aborted),
            (15, b_non_opaque_leaf),
        ];
        for &(k, cond) in &counts {
            let add = self.s.m.select(c, cond, one, zero);
            let at = self.s.m.i32(4 * k);
            self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, add]);
        }
        // The first mismatch, whole.
        let mut wrong = miss_hit;
        for cond in [hit_miss, b_inst, b_leaf, b_kind, b_t, b_ij] {
            wrong = self.s.m.bin(c, Bin::Or, wrong, cond);
        }
        let wrong_one = self.s.m.select(c, wrong, one, zero);
        // Per walk (address 8: the walk's number, `rtpatch`), from dword 40,
        // sixteen a walk: rays, mismatches, the host nothing where the walk
        // hit, the reverse; both a hit and other: instance, leaf, kind,
        // distance; both a hit and something other (8); the first of
        // those: the walk's and the host's distance, instance, leaf, kind
        // (9-14). 128 walks (8 for each of up to 16 known programs); the
        // spill of what is not the first at byte 8448 (the buffer: 16 KiB).
        let (mask127, sixty_four, first_dword) = (self.s.m.i32(127), self.s.m.i32(64), self.s.m.i32(160));
        let id = self.s.m.bin(c, Bin::And, x[8], mask127);
        let base = self.s.m.bin(c, Bin::Mul, id, sixty_four);
        let base = self.s.m.bin(c, Bin::Add, base, first_dword);
        let mut b_wrong = b_inst;
        for cond in [b_leaf, b_kind, b_t, b_ij] {
            b_wrong = self.s.m.bin(c, Bin::Or, b_wrong, cond);
        }
        let mut b_seen = zero;
        for (k, cond) in [yes_b, wrong, miss_hit, hit_miss, b_inst, b_leaf, b_kind, b_t, b_wrong].into_iter().enumerate() {
            let add = self.s.m.select(c, cond, one, zero);
            let offset = self.s.m.i32(4 * k as u32);
            let at = self.s.m.bin(c, Bin::Add, base, offset);
            b_seen = self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, add]);
        }
        // The host a hit where the walk had none, by where on the ray
        // (from byte 9216, eight dwords a walk): within 0.05, 1 and 64 of
        // the walk's extent, and within 64 of its start; aborted walks, of
        // them the host a hit; the host a non-opaque hit where the walk had
        // none.
        let stride = self.s.m.i32(32);
        let g_base = self.s.m.bin(c, Bin::Mul, id, stride);
        let g_first = self.s.m.i32(9216);
        let g_base = self.s.m.bin(c, Bin::Add, g_base, g_first);
        let gap = self.s.m.bin(c, Bin::Sub, ct, t);
        let near = |limit: u32, value: V, this: &mut Self| {
            let l = this.s.m.f32(limit);
            let under = this.s.m.cmp(c, pred::OLT, value, l);
            this.s.m.bin(c, Bin::And, hit_miss, under)
        };
        let aborted_miss = self.s.m.bin(c, Bin::And, aborted, hit_miss);
        let non_opaque_miss = self.s.m.bin(c, Bin::And, ours_non_opaque, c_miss);
        let gaps = [
            near(0x3D4C_CCCD, gap, self),
            near(0x3F80_0000, gap, self),
            near(0x4280_0000, gap, self),
            near(0x4280_0000, t, self),
            aborted,
            aborted_miss,
            non_opaque_miss,
        ];
        for (k, cond) in gaps.into_iter().enumerate() {
            let add = self.s.m.select(c, cond, one, zero);
            let offset = self.s.m.i32(4 * k as u32);
            let at = self.s.m.bin(c, Bin::Add, g_base, offset);
            self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, add]);
        }
        let b_first = self.s.m.cmp(c, pred::EQ, b_seen, zero);
        let b_first = self.s.m.bin(c, Bin::And, b_first, b_wrong);
        let eight = self.s.m.i32(8);
        // 15: the host's kind << 8 | the walk's.
        let host_kind = self.s.m.bin(c, Bin::Shl, kind, eight);
        let kinds = self.s.m.bin(c, Bin::Or, host_kind, x[3]);
        for (k, &value) in [x[0], t_bits, x[5], instance, x[4], leaf, kinds].iter().enumerate() {
            let offset = self.s.m.i32(4 * (9 + k as u32));
            let real = self.s.m.bin(c, Bin::Add, base, offset);
            let junk = self.s.m.i32(8448 + 64 + 4 * k as u32);
            let at = self.s.m.select(c, b_first, real, junk);
            self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, eight, at, iu, iu, value]);
        }
        // Another instance alone (the same leaf, the same distance): one a
        // frame for the twin instances' dump (`victory-gpu` `rtmirror.rs`
        // `twins_prune` clears the count at byte 24512 after it reads): the
        // walk's instance, the host's, the leaf, the distance, the top
        // level's title address (low, high) from 24516.
        let not_leaf = self.s.m.bin(c, Bin::Xor, b_leaf, yes_b);
        let not_t = self.s.m.bin(c, Bin::Xor, b_t, yes_b);
        let inst_only = and(b_inst, not_leaf, self);
        let inst_only = and(inst_only, not_t, self);
        let inst_add = self.s.m.select(c, inst_only, one, zero);
        let inst_at = self.s.m.i32(24512);
        let inst_seen = self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, inst_at, iu, iu, inst_add]);
        let inst_first = self.s.m.cmp(c, pred::EQ, inst_seen, zero);
        let inst_first = self.s.m.bin(c, Bin::And, inst_first, inst_only);
        for (k, &value) in [x[5], instance, leaf, t_bits, w[0], w[1]].iter().enumerate() {
            let real = self.s.m.i32(24516 + 4 * k as u32);
            let junk = self.s.m.i32(8448 + 96 + 4 * k as u32);
            let at = self.s.m.select(c, inst_first, real, junk);
            let eight = self.s.m.i32(8);
            self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, eight, at, iu, iu, value]);
        }
        let at = self.s.m.i32(4 * 20);
        let seen = self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, wrong_one]);
        let first = self.s.m.cmp(c, pred::EQ, seen, zero);
        let first = self.s.m.bin(c, Bin::And, first, wrong);
        let sample = [x[4], leaf, x[5], instance, x[3], kind, x[0], t_bits, x[1], u_bits, x[2], v_bits, geometry];
        let eight = self.s.m.i32(8);
        for (k, &value) in sample.iter().enumerate() {
            let real = self.s.m.i32(4 * (21 + k as u32));
            let junk = self.s.m.i32(8448 + 4 * k as u32);
            let at = self.s.m.select(c, first, real, junk);
            self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, eight, at, iu, iu, value]);
        }
        self.s.m.terminate(c, Term::Br(after));
        self.cur = after;
        [zero; 4]
    }

    /// Mode 7 for a first-hit walk (its results in
    /// [`crate::rtpatch::FIRST_CHECKED`]), after the program's own walk ran
    /// from the same start: address 0 the program's result (0 nothing), 1
    /// the host's (mode 0: 0 nothing, 1 a hit, `0xFFFFFFFF` no mirror), 2
    /// the walk's number. Counts dword 1 (rays) and, per walk (as
    /// [`Self::bvh_verify`]), rays, mismatches, the host nothing where the
    /// walk hit, the reverse.
    fn bvh_verify_first(&mut self, x: &[V]) -> [V; 4] {
        let i32t = self.s.t.i32;
        let zero = self.s.m.i32(0);
        let minus = self.s.m.i32(0xffff_ffff);
        let c = self.cur;
        let traced = self.s.m.cmp(c, pred::NE, x[1], minus);
        let (yes, after) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, yes, after));
        self.cur = yes;
        let c = self.cur;
        let h = self.s.root_uav_handle(crate::emit::SLOT_RT_COUNTS);
        let iu = self.s.m.undef(i32t);
        let one = self.s.m.i32(1);
        let yes_b = self.s.m.bool(true);
        let ours_hit = self.s.m.cmp(c, pred::NE, x[1], zero);
        let c_hit = self.s.m.cmp(c, pred::NE, x[0], zero);
        let ours_miss = self.s.m.bin(c, Bin::Xor, ours_hit, yes_b);
        let c_miss = self.s.m.bin(c, Bin::Xor, c_hit, yes_b);
        let miss_hit = self.s.m.bin(c, Bin::And, ours_miss, c_hit);
        let hit_miss = self.s.m.bin(c, Bin::And, ours_hit, c_miss);
        let wrong = self.s.m.bin(c, Bin::Or, miss_hit, hit_miss);
        let at = self.s.m.i32(4);
        self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, one]);
        let (mask127, sixty_four, first_dword) = (self.s.m.i32(127), self.s.m.i32(64), self.s.m.i32(160));
        let id = self.s.m.bin(c, Bin::And, x[2], mask127);
        let base = self.s.m.bin(c, Bin::Mul, id, sixty_four);
        let base = self.s.m.bin(c, Bin::Add, base, first_dword);
        for (k, cond) in [yes_b, wrong, miss_hit, hit_miss].into_iter().enumerate() {
            let add = self.s.m.select(c, cond, one, zero);
            let offset = self.s.m.i32(4 * k as u32);
            let at = self.s.m.bin(c, Bin::Add, base, offset);
            self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, at, iu, iu, add]);
        }
        self.s.m.terminate(c, Term::Br(after));
        self.cur = after;
        [zero; 4]
    }

    /// Hardware BVH ray-node intersection via AMD D3D12 shader intrinsics
    /// (`AmdExtD3DShaderIntrinsics_IntersectBvhNode`, opcode `0x22`).
    ///
    /// Translates the guest 64-bit node address to a 64-bit host GPU VA via a
    /// per-lane 1-entry 64 KiB page-VA cache backed by `SLOT_MEMORY_VAS`. Bit 0
    /// of `va_lo` (`NEXT_PAGE_CONTIGUOUS`) lets contiguous straddling 128-byte
    /// `BOX32` nodes stay on the hardware path; unmapped nodes record a fault
    /// in `SLOT_FAULTS` and return `NONE`/`MISS` directly; only non-contiguous
    /// straddling `BOX32` nodes fall back to software [`Self::bvh_boxes`].
    #[allow(clippy::too_many_arguments)]
    fn bvh_hw(
        &mut self,
        low: V,
        high: V,
        pointer: V,
        ray_bits: &[V],
        ray: &Ray,
        sort: bool,
        guard: Option<V>,
        opcode: u8,
    ) -> Vec<V> {
        use super::super::shader::{MEMORY_PAGES, SLOT_MEMORY_VAS};

        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let two = self.s.m.i32(2);
        let i32t = self.s.t.i32;
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k3, k4, k5, k6, k7) = (
            self.s.m.i32(3),
            self.s.m.i32(4),
            self.s.m.i32(5),
            self.s.m.i32(6),
            self.s.m.i32(7),
        );
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let is_valid = self.s.m.cmp(head, pred::IULT, kind, k6);
        let lookup_block = self.s.m.new_block();
        let hw_block = self.s.m.new_block();
        let slow_block = self.s.m.new_block();
        let fault_block = self.s.m.new_block();
        let straddle_box32_block = self.s.m.new_block();
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(is_valid, lookup_block, join));

        // Look up the 64-bit host GPU VA for this 64 KiB guest page, checking
        // the per-lane 1-entry cache first when `bvh_va_cache_on()` is enabled.
        self.cur = lookup_block;
        let lc = lookup_block;
        let (k16, k8) = (self.s.m.i32(16), self.s.m.i32(0xFF));
        let page_lo = self.s.m.bin(lc, Bin::LShr, low, k16);
        let page_hi = self.s.m.bin(lc, Bin::And, high, k8);
        let page_hi = self.s.m.bin(lc, Bin::Shl, page_hi, k16);
        let page = self.s.m.bin(lc, Bin::Or, page_lo, page_hi);
        let last = self.s.m.i32(MEMORY_PAGES - 1);
        let page = self
            .s
            .op(lc, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        self.s.m.tag(page, Tag::Clamp);
        let (iu, both, align) = (
            self.s.m.undef(i32t),
            self.s.m.i8(3),
            self.s.m.i32(4),
        );

        let (cc, va_lo, va_hi) = if super::bvh_va_cache_on() {
            let cache_hit_block = self.s.m.new_block();
            let cache_miss_block = self.s.m.new_block();
            let check_block = self.s.m.new_block();
            let cache = self.s.bvh_va_cache();
            let p_page = self.s.m.element(lc, cache, zero);
            let cached_page = self.s.m.load(lc, p_page);
            let cache_hit = self.s.m.cmp(lc, pred::EQ, page, cached_page);
            self.s
                .m
                .terminate(lc, Term::CondBr(cache_hit, cache_hit_block, cache_miss_block));

            self.cur = cache_hit_block;
            let hit_p_lo = self.s.m.element(cache_hit_block, cache, one);
            let hit_p_hi = self.s.m.element(cache_hit_block, cache, two);
            let hit_va_lo = self.s.m.load(cache_hit_block, hit_p_lo);
            let hit_va_hi = self.s.m.load(cache_hit_block, hit_p_hi);
            self.s.m.terminate(cache_hit_block, Term::Br(check_block));

            self.cur = cache_miss_block;
            let vas = self.s.root_srv_handle(SLOT_MEMORY_VAS);
            let va_off = self.s.m.bin(cache_miss_block, Bin::Shl, page, k3);
            let loaded = self.s.op(
                cache_miss_block,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[vas, va_off, iu, both, align],
            );
            let f_lo = self.s.m.extract(cache_miss_block, loaded, 0);
            let miss_va_lo = self.as_int(f_lo);
            let f_hi = self.s.m.extract(cache_miss_block, loaded, 1);
            let miss_va_hi = self.as_int(f_hi);
            let miss_p_page = self.s.m.element(cache_miss_block, cache, zero);
            self.s.m.store(cache_miss_block, miss_p_page, page);
            let miss_p_lo = self.s.m.element(cache_miss_block, cache, one);
            self.s.m.store(cache_miss_block, miss_p_lo, miss_va_lo);
            let miss_p_hi = self.s.m.element(cache_miss_block, cache, two);
            self.s.m.store(cache_miss_block, miss_p_hi, miss_va_hi);
            self.s.m.terminate(cache_miss_block, Term::Br(check_block));

            self.cur = check_block;
            let va_lo = self.s.m.phi(check_block, i32t);
            self.s.m.set_phi(
                va_lo,
                vec![(hit_va_lo, cache_hit_block), (miss_va_lo, cache_miss_block)],
            );
            let va_hi = self.s.m.phi(check_block, i32t);
            self.s.m.set_phi(
                va_hi,
                vec![(hit_va_hi, cache_hit_block), (miss_va_hi, cache_miss_block)],
            );
            (check_block, va_lo, va_hi)
        } else {
            let vas = self.s.root_srv_handle(SLOT_MEMORY_VAS);
            let va_off = self.s.m.bin(lc, Bin::Shl, page, k3);
            let loaded = self.s.op(
                lc,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[vas, va_off, iu, both, align],
            );
            let f_lo = self.s.m.extract(lc, loaded, 0);
            let va_lo = self.as_int(f_lo);
            let f_hi = self.s.m.extract(lc, loaded, 1);
            let va_hi = self.as_int(f_hi);
            (lc, va_lo, va_hi)
        };

        let mask16 = self.s.m.i32(0xFFFF);
        let within = self.s.m.bin(cc, Bin::And, low, mask16);
        let max_hi = self.s.m.i32(MEMORY_PAGES >> 16);
        let in_dir = self.s.m.cmp(cc, pred::IULT, high, max_hi);
        let not1 = self.s.m.i32(!1u32);
        let va_lo_addr = self.s.m.bin(cc, Bin::And, va_lo, not1);
        let next_bit = self.s.m.bin(cc, Bin::And, va_lo, one);
        let next_contig = self.s.m.cmp(cc, pred::NE, next_bit, zero);
        let va_or = self.s.m.bin(cc, Bin::Or, va_lo_addr, va_hi);
        let mapped = self.s.m.cmp(cc, pred::NE, va_or, zero);
        let is_box32 = self.s.m.cmp(cc, pred::EQ, kind, k5);
        let btrue = self.s.m.bool(true);
        let not_contig = self.s.m.bin(cc, Bin::Xor, next_contig, btrue);
        let need_box32_fit = self.s.m.bin(cc, Bin::And, is_box32, not_contig);
        let last_slot = self.s.m.i32(0xFFC0);
        let at_end = self.s.m.cmp(cc, pred::EQ, within, last_slot);
        let straddles = self.s.m.bin(cc, Bin::And, need_box32_fit, at_end);
        let fits_in_page = self.s.m.bin(cc, Bin::Xor, straddles, btrue);
        let ok0 = self.s.m.bin(cc, Bin::And, mapped, in_dir);
        let use_hw = self.s.m.bin(cc, Bin::And, ok0, fits_in_page);
        self.s
            .m
            .terminate(cc, Term::CondBr(use_hw, hw_block, slow_block));

        // Hardware BVH4 intersection via AMD's shader-intrinsics magic UAV.
        self.cur = hw_block;
        let node_lo = self.s.m.bin(hw_block, Bin::Add, va_lo_addr, within);
        let carry_bit = self.s.m.cmp(hw_block, pred::IULT, node_lo, va_lo_addr);
        let carry = self.s.m.cast(hw_block, Cast::ZExt, carry_bit, i32t);
        let node_hi = self.s.m.bin(hw_block, Bin::Add, va_hi, carry);
        let k29 = self.s.m.i32(29);
        let sh_lo = self.s.m.bin(hw_block, Bin::LShr, node_lo, k3);
        let hi_bits = self.s.m.bin(hw_block, Bin::Shl, node_hi, k29);
        let ptr_lo_raw = self.s.m.bin(hw_block, Bin::Or, sh_lo, hi_bits);
        let ptr_lo = self.s.m.bin(hw_block, Bin::Or, ptr_lo_raw, kind);
        let ptr_hi = self.s.m.bin(hw_block, Bin::LShr, node_hi, k3);

        let amd_uav = self.s.amd_ext_handle();
        let phase0 = self.s.m.i32(0x5000_0000 | u32::from(opcode));
        let phase1 = self.s.m.i32(0x5100_0000 | u32::from(opcode));
        // AmdExtIntersectBvhNodeFlag: BoxSortEnable (1) | ReturnBarycentrics (2).
        let flags_val = self.s.m.i32(u32::from(sort) | 2);
        let args: [V; 14] = [
            ptr_lo,
            ptr_hi,
            ray_bits[0],
            ray_bits[1],
            ray_bits[2],
            ray_bits[3],
            ray_bits[4],
            ray_bits[5],
            ray_bits[6],
            ray_bits[7],
            ray_bits[8],
            ray_bits[9],
            flags_val,
            zero,
        ];
        for (idx, &val) in args.iter().enumerate() {
            let idx_c = self.s.m.i32(idx as u32);
            self.s.op(
                hw_block,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32t,
                79,
                &[amd_uav, phase0, iu, iu, idx_c, val],
            );
        }
        let mut hw_res = [zero; 4];
        for (idx, dst_val) in hw_res.iter_mut().enumerate() {
            let idx_c = self.s.m.i32(idx as u32);
            *dst_val = self.s.op(
                hw_block,
                "atomicCompareExchange.i32",
                Attr::NoUnwind,
                i32t,
                79,
                &[amd_uav, phase1, iu, iu, idx_c, zero],
            );
        }
        self.s.m.terminate(hw_block, Term::Br(join));

        // Split `!use_hw` into `fault_block` (unmapped/out-of-directory) and
        // `straddle_box32_block` (only non-contiguous straddling `BOX32`).
        self.s.m.terminate(
            slow_block,
            Term::CondBr(ok0, straddle_box32_block, fault_block),
        );

        // Unmapped or out-of-directory node: record deferred fault (if `in_dir`)
        // and return `NONE` (box) or `MISS` (triangle) directly.
        self.cur = fault_block;
        self.record_memory_fault(in_dir, page);
        let fault_end = self.cur;
        let pair = self.s.m.bin(fault_end, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(fault_end, pred::EQ, pair, k4);
        let none_v = self.s.m.i32(bvh::NONE);
        let fault_res: [V; 4] = std::array::from_fn(|k| {
            let miss = self.s.m.i32(bvh::MISS[k].to_bits());
            self.s.m.select(fault_end, is_box, none_v, miss)
        });
        self.s.m.terminate(fault_end, Term::Br(join));

        // Non-contiguous straddling `BOX32`: software box fallback.
        self.cur = straddle_box32_block;
        let at = self.bvh_memory(low, high, None);
        let first_all = self.bvh_node_words(at, None, 0, 16);
        let straddle_res = self.bvh_boxes(at, &first_all, kind, ray, sort);
        let straddle_end = self.cur;
        self.s.m.terminate(straddle_end, Term::Br(join));

        self.cur = join;
        let other = bvh::MISS.map(|f| self.s.m.i32(f.to_bits()));
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (other[k], head),
                    (hw_res[k], hw_block),
                    (fault_res[k], fault_end),
                    (straddle_res[k], straddle_end),
                ],
            );
            results.push((phi, zero));
        }
        self.end_guarded(gate, &results)
    }

    /// Title memory at `low`/`high` for a node's bytes: one non-uniform heap
    /// handle per node lookup (`ArenaPool 0` puts all BVH arenas in one slot,
    /// so AMD's waterfall finishes in 1 iteration without duplicating loads).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>) -> NodeAt {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            let copy = self.s.m.i32(0);
            return NodeAt::Memory {
                handle,
                byte: at,
                low,
                high,
                mapped: inside,
                copy,
            };
        }
        let (copy, base, byte, mapped) = self.memory_lookup(low, high, guard, false);
        let handle = self.memory_handle_dynamic(base, copy);
        NodeAt::Memory {
            handle,
            byte,
            low,
            high,
            mapped,
            copy,
        }
    }

    /// The host card's own node test (`VICTORY_BVH_HW`): AMD's
    /// `IntersectBvhNode` shader intrinsic on the node at `byte` of the BVH
    /// arena pool (copy 1), whose GPU address the host gives as user data.
    /// Fourteen compare-exchanges on the intrinsics UAV hand the driver the
    /// operands (instruction word phase 0), four more take the result (phase
    /// 1): the node pointer as `address >> 3 | kind`, the ray, and the flags
    /// (bit 0 sorted boxes, bit 1 barycentrics). Box results are the
    /// instruction's; a triangle's numerators and denominator come at another
    /// scale than [`bvh::intersect`]'s, with the same quotients and signs.
    fn bvh_card(&mut self, byte: V, kind: V, operands: &[V], sort: bool) -> [V; 4] {
        use crate::emit::{SLOT_AMD_EXT, USER_ARENA_ADDRESS};
        const INTERSECT_BVH_NODE: u32 = 0x22;
        let word = |phase: u32| 5 << 28 | phase << 24 | INTERSECT_BVH_NODE;
        let low = self.host_word(crate::RootType::Other(USER_ARENA_ADDRESS), 0, 0);
        let high = self.host_word(crate::RootType::Other(USER_ARENA_ADDRESS + 1), 0, 0);
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let zero = self.s.m.i32(0);
        let base = self.join64(low, high);
        let offset = self.join64(byte, zero);
        let address = self.s.m.bin(c, Bin::Add, base, offset);
        let k3 = self.s.m.int_const(i64t, 3);
        let pointer = self.s.m.bin(c, Bin::LShr, address, k3);
        let kind64 = self.join64(kind, zero);
        let pointer = self.s.m.bin(c, Bin::Or, pointer, kind64);
        self.s.flags |= flags::INT64;
        let (pointer_low, pointer_high) = self.split64(pointer);
        let h = self.s.root_uav_handle(SLOT_AMD_EXT);
        let i32t = self.s.t.i32;
        let iu = self.s.m.undef(i32t);
        let mut input = vec![pointer_low, pointer_high];
        input.extend_from_slice(operands);
        input.push(self.s.m.i32(if sort { 3 } else { 2 }));
        input.push(zero);
        let c = self.cur;
        let phase0 = self.s.m.i32(word(0));
        for (k, &v) in input.iter().enumerate() {
            let index = self.s.m.i32(k as u32);
            self.s.op(c, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79, &[h, phase0, iu, iu, index, v]);
        }
        let phase1 = self.s.m.i32(word(1));
        let mut out = [zero; 4];
        for (k, o) in out.iter_mut().enumerate() {
            let index = self.s.m.i32(k as u32);
            *o = self.s.op(c, "atomicCompareExchange.i32", Attr::NoUnwind, i32t, 79, &[h, phase1, iu, iu, index, zero]);
        }
        out
    }

    /// The 24 box words of a 128-byte node past its first 64 bytes (its
    /// bytes 64-111), and whether their page has a copy (None for a node in
    /// a host buffer). Goes on in another block.
    ///
    /// In title memory the second half is in the first half's page, and so
    /// at 64 bytes on in the same copy, unless the node starts in the last
    /// 64 bytes of a 64 KiB page: only then is the directory looked at
    /// again and another copy's view taken (in a branch the lanes of a node
    /// in one page skip). [`super::super::bvh_page_reuse`] off: always, as
    /// before.
    fn bvh_second_words(&mut self, at: NodeAt) -> (Vec<V>, Option<V>) {
        let (low, mapped) = match at {
            NodeAt::Memory { low, mapped, .. } => (low, mapped),
            NodeAt::Buffer { .. } => {
                let second = self.bvh_second_half(at);
                return (self.bvh_node_words(second, None, 0, 12), None);
            }
        };
        if !super::super::bvh_page_reuse() {
            let second = self.bvh_second_half(at);
            let mapped = match second {
                NodeAt::Memory { mapped, .. } => mapped,
                NodeAt::Buffer { .. } => unreachable!(),
            };
            return (self.bvh_node_words(second, None, 0, 12), Some(mapped));
        }
        // Read as if in the same page: right unless the node crosses into
        // the next one, where these reads are replaced below (they stay in
        // the view, or read zeros past its end).
        let near = self.bvh_node_words(at, None, 64, 12);
        let from = self.cur;
        let (page, last) = (self.s.m.i32(0xFFFF), self.s.m.i32(0x1_0000 - 64));
        let within = self.s.m.bin(from, Bin::And, low, page);
        let crosses = self.s.m.cmp(from, pred::IUGE, within, last);
        let (look, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(from, Term::CondBr(crosses, look, join));
        self.cur = look;
        let second = self.bvh_second_half(at);
        let far = self.bvh_node_words(second, None, 0, 12);
        let far_mapped = match second {
            NodeAt::Memory { mapped, .. } => mapped,
            NodeAt::Buffer { .. } => unreachable!(),
        };
        let look_end = self.cur;
        self.s.m.terminate(look_end, Term::Br(join));
        self.cur = join;
        let i32t = self.s.t.i32;
        let words = near
            .iter()
            .zip(&far)
            .map(|(&n, &f)| {
                let phi = self.s.m.phi(join, i32t);
                self.s.m.set_phi(phi, vec![(n, from), (f, look_end)]);
                phi
            })
            .collect();
        let i1t = self.s.m.type_of(mapped);
        let there = self.s.m.phi(join, i1t);
        self.s.m.set_phi(there, vec![(mapped, from), (far_mapped, look_end)]);
        (words, Some(there))
    }

    /// The second 64 bytes of a 128-byte node: in a page, and in a copy, of
    /// their own maybe. Goes on in another block.
    fn bvh_second_half(&mut self, at: NodeAt) -> NodeAt {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                NodeAt::Buffer { handle, byte }
            }
            NodeAt::Memory { low, high, .. } => {
                let (low, high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                self.bvh_memory(low, high, None)
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let align_bytes = if base.is_none() && offset.is_multiple_of(16) { 16 } else { 4 };
        let (handle, byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        self.raw_load_words(handle, byte, base, offset, count, align_bytes)
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// Tests a single AABB (`[min_x, min_y, min_z, max_x, max_y, max_z]`)
    /// against `ray` in `self.cur`, returning `(hit_child_or_none, enter_or_inf)`.
    #[allow(clippy::too_many_arguments)]
    fn bvh_test_box(
        &mut self,
        bx: [V; 6],
        child: V,
        mapped: Option<V>,
        ray: &Ray,
        inverse: [V; 3],
        none: V,
        infinity: V,
        fzero: V,
        sort: bool,
    ) -> (V, V) {
        let c = self.cur;
        let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
        for a in 0..3 {
            // Keep `(b - origin) * inverse` exact: when `dir[a] == 0`,
            // `inverse[a]` is `±f32::MAX` and `origin * inverse` overflows
            // to `±inf` for `|origin| > 1`, making `fma(b, inv, -inf)` NaN.
            let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
            let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
            let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
            let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
            near[a] = self.binary(36, low, high);
            far[a] = self.binary(35, low, high);
        }
        let enter = self.binary(35, near[0], near[1]);
        let enter = self.binary(35, enter, near[2]);
        let leave = self.binary(36, far[0], far[1]);
        let leave = self.binary(36, leave, far[2]);
        let from = self.binary(35, enter, fzero);
        // Ordered compares: a NaN anywhere is a miss.
        let through = self.s.m.cmp(c, pred::OGE, leave, from);
        let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
        let off = self.is_nan_f32(bx[0]);
        let on = self.s.m.bool(true);
        let on = self.s.m.bin(c, Bin::Xor, off, on);
        let hit = self.s.m.bin(c, Bin::And, through, before);
        let hit = self.s.m.bin(c, Bin::And, hit, on);
        let has_child = self.s.m.cmp(c, pred::NE, child, none);
        let hit = self.s.m.bin(c, Bin::And, hit, has_child);
        let hit = match mapped {
            Some(there) => self.s.m.bin(c, Bin::And, hit, there),
            None => hit,
        };
        let id = self.s.m.select(c, hit, child, none);
        let dist = if sort {
            self.s.m.select(c, hit, enter, infinity)
        } else {
            infinity
        };
        (id, dist)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    ///
    /// Tests boxes one at a time inside each branch (consuming boxes 0-1
    /// before loading the second 64 bytes of a 32-bit node, and unpacking
    /// only 6 `f16` coordinates at a time for a 16-bit node) so only the 4
    /// child IDs (+ 4 distances when sorting) cross the join block instead of
    /// 24 float PHIs.
    fn bvh_boxes(&mut self, at: NodeAt, first_all: &[V], kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = &first_all[0..4];
        let first_words = &first_all[4..16];
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let first_mapped = match at {
            NodeAt::Memory { mapped, .. } => Some(mapped),
            NodeAt::Buffer { .. } => None,
        };
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));

        // 32-bit floats: test boxes 0 and 1 from `first_words` BEFORE fetching
        // the second 64 bytes so those 12 VGPRs are free across `bvh_second_words`.
        self.cur = wide_block;
        let mut wide_ids = [none; 4];
        let mut wide_dists = [infinity; 4];
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(first_words[6 * n + k]));
            (wide_ids[n], wide_dists[n]) = self.bvh_test_box(
                bx,
                children[n],
                first_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let (rest, second_mapped) = self.bvh_second_words(at);
        let both_mapped = match (first_mapped, second_mapped) {
            (Some(first), Some(last)) => Some(self.s.m.bin(self.cur, Bin::And, first, last)),
            _ => None,
        };
        for n in 0..2 {
            let bx = std::array::from_fn(|k| self.as_float(rest[6 * n + k]));
            (wide_ids[2 + n], wide_dists[2 + n]) = self.bvh_test_box(
                bx,
                children[2 + n],
                both_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let wide_end = self.cur;
        self.s.m.terminate(wide_end, Term::Br(join));

        // 16-bit floats: unpack only one box (6 halves from 3 dwords) at a time
        // and run its slab test immediately so peak live floats stay at 6.
        self.cur = half_block;
        let f32t = self.s.t.f32;
        let k16 = self.s.m.i32(16);
        let mut half_ids = [none; 4];
        let mut half_dists = [infinity; 4];
        for n in 0..4 {
            let bx = std::array::from_fn(|k| {
                let mut h = first_words[3 * n + k / 2];
                if k % 2 == 1 {
                    h = self.s.m.bin(half_block, Bin::LShr, h, k16);
                }
                // The conversion reads the low 16 bits.
                self.s.op(
                    half_block,
                    "legacyF16ToF32",
                    Attr::ReadNone,
                    f32t,
                    131,
                    &[h],
                )
            });
            (half_ids[n], half_dists[n]) = self.bvh_test_box(
                bx,
                children[n],
                first_mapped,
                ray,
                inverse,
                none,
                infinity,
                fzero,
                sort,
            );
        }
        let half_end = self.cur;
        self.s.m.terminate(half_end, Term::Br(join));

        self.cur = join;
        let c = join;
        let i32t = self.s.t.i32;
        let mut ids = [none; 4];
        for n in 0..4 {
            let phi = self.s.m.phi(c, i32t);
            self.s
                .m
                .set_phi(phi, vec![(wide_ids[n], wide_end), (half_ids[n], half_end)]);
            ids[n] = phi;
        }
        if sort {
            let mut distances = [infinity; 4];
            for n in 0..4 {
                let phi = self.s.m.phi(c, f32t);
                self.s
                    .m
                    .set_phi(phi, vec![(wide_dists[n], wide_end), (half_dists[n], half_end)]);
                distances[n] = phi;
            }
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        ids
    }

    /// Extracts the 9 vertex dwords (`3 x 3` floats) of triangle `kind` (`0..=3`)
    /// directly from the already-fetched 64-byte node (`first_all[0..16]`),
    /// avoiding a dependent `id -> vertex` load stall and extra waterfalls.
    fn bvh_triangle_words(&mut self, first_all: &[V], kind: V) -> Vec<V> {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60 (`first_all[15]`): which
        // of its vertices barycentric I and J weigh.
        let id = first_all[15];
        let (k0, k1, k2, k3, k4, k15) = (
            k(self, 0),
            k(self, 1),
            k(self, 2),
            k(self, 3),
            k(self, 4),
            k(self, 15),
        );
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each (`0..=4`).
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut out = Vec::with_capacity(9);
        for n in [first, i, j] {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let v1 = self.s.m.cmp(c, pred::EQ, vertex, k1);
            let v2 = self.s.m.cmp(c, pred::EQ, vertex, k2);
            let v3 = self.s.m.cmp(c, pred::EQ, vertex, k3);
            let v4 = self.s.m.cmp(c, pred::EQ, vertex, k4);
            for a in 0..3 {
                let w = self.s.m.select(c, v1, first_all[3 + a], first_all[a]);
                let w = self.s.m.select(c, v2, first_all[6 + a], w);
                let w = self.s.m.select(c, v3, first_all[9 + a], w);
                let w = self.s.m.select(c, v4, first_all[12 + a], w);
                out.push(w);
            }
        }
        out
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, first_all: &[V], kind: V, ray: &Ray) -> [V; 4] {
        let verts = self.bvh_triangle_words(first_all, kind);
        let c = self.cur;
        let mut p = Vec::with_capacity(3);
        for v in verts.chunks_exact(3) {
            // Relative to the ray's origin.
            let r: Vec<V> = (0..3)
                .map(|a| {
                    let f = self.as_float(v[a]);
                    self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
                })
                .collect();
            p.push([r[0], r[1], r[2]]);
        }
        // The ray's largest axis z, and x and y after it in an order that
        // keeps the winding.
        let fzero = self.s.m.f32(0);
        let size = ray.direction.map(|d| self.unary(6, d));
        let xy = self.s.m.cmp(c, pred::OGE, size[0], size[1]);
        let xz = self.s.m.cmp(c, pred::OGE, size[0], size[2]);
        let yz = self.s.m.cmp(c, pred::OGE, size[1], size[2]);
        let z0 = self.s.m.bin(c, Bin::And, xy, xz);
        let on = self.s.m.bool(true);
        let not_xy = self.s.m.bin(c, Bin::Xor, xy, on);
        let z1 = self.s.m.bin(c, Bin::And, not_xy, yz);
        // Component (kz + n) % 3 of `q`.
        let pick = |l: &mut Self, q: [V; 3], n: usize| {
            let rest = l.s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
            l.s.m.select(c, z0, q[n % 3], rest)
        };
        let dz = pick(self, ray.direction, 0);
        let backwards = self.s.m.cmp(c, pred::OLT, dz, fzero);
        // (x, y, z) of `q`: the two after the largest axis, swapped for a
        // ray that runs backwards along it.
        let axes = |l: &mut Self, q: [V; 3]| {
            let (x, y) = (pick(l, q, 1), pick(l, q, 2));
            [
                l.s.m.select(c, backwards, y, x),
                l.s.m.select(c, backwards, x, y),
                pick(l, q, 0),
            ]
        };
        let d = axes(self, ray.direction);
        let sz = pick(self, ray.inverse, 0);
        let sx = self.s.m.bin(c, Bin::Mul, d[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, d[1], sz);
        let mut sheared = Vec::with_capacity(3);
        for r in p {
            let r = axes(self, r);
            let x = self.s.m.bin(c, Bin::Mul, sx, r[2]);
            let x = self.s.m.bin(c, Bin::Sub, r[0], x);
            let y = self.s.m.bin(c, Bin::Mul, sy, r[2]);
            let y = self.s.m.bin(c, Bin::Sub, r[1], y);
            let z = self.s.m.bin(c, Bin::Mul, sz, r[2]);
            sheared.push((x, y, z));
        }
        let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared[..] else {
            unreachable!()
        };
        // p * q - r * s.
        let cross = |l: &mut Self, p: V, q: V, r: V, s: V| {
            let a = l.s.m.bin(c, Bin::Mul, p, q);
            let b = l.s.m.bin(c, Bin::Mul, r, s);
            l.s.m.bin(c, Bin::Sub, a, b)
        };
        let u = cross(self, cx, by, cy, bx);
        let v = cross(self, ax, cy, ay, cx);
        let w = cross(self, bx, ay, by, ax);
        let any = |l: &mut Self, p: u8| {
            let a = l.s.m.cmp(c, p, u, fzero);
            let b = l.s.m.cmp(c, p, v, fzero);
            let d = l.s.m.cmp(c, p, w, fzero);
            let a = l.s.m.bin(c, Bin::Or, a, b);
            l.s.m.bin(c, Bin::Or, a, d)
        };
        let behind = any(self, pred::OLT);
        let before = any(self, pred::OGT);
        let outside = self.s.m.bin(c, Bin::And, behind, before);
        let inside = self.s.m.bin(c, Bin::Xor, outside, on);
        let det = self.s.m.bin(c, Bin::Add, v, w);
        let det = self.s.m.bin(c, Bin::Add, u, det);
        let t = self.s.m.bin(c, Bin::Mul, u, az);
        let t2 = self.s.m.bin(c, Bin::Mul, v, bz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        let t2 = self.s.m.bin(c, Bin::Mul, w, cz);
        let t = self.s.m.bin(c, Bin::Add, t, t2);
        // The distance is not negative: the numerator has the
        // denominator's sign (or is 0). Ordered compares: a denominator
        // of 0 or a NaN is a miss.
        let front = self.s.m.cmp(c, pred::OGT, det, fzero);
        let front_ahead = self.s.m.cmp(c, pred::OGE, t, fzero);
        let front = self.s.m.bin(c, Bin::And, front, front_ahead);
        let back = self.s.m.cmp(c, pred::OLT, det, fzero);
        let back_ahead = self.s.m.cmp(c, pred::OLE, t, fzero);
        let back = self.s.m.bin(c, Bin::And, back, back_ahead);
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        let miss = bvh::MISS.map(|f| self.s.m.f32(f.to_bits()));
        let out = [t, det, v, w];
        std::array::from_fn(|n| {
            let f = self.s.m.select(c, hit, out[n], miss[n]);
            self.as_int(f)
        })
    }
}
