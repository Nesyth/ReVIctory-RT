//! The console program's instruction mix in a saved title shader container
//! (`VICTORY_SHADER_SAVE`'s `.cdxil`), to set against the host compiler's
//! output for the same shader (RGA): how many instructions of each name.
//!
//! `cargo run --release -p victory-shader --example console_mix -- <file.cdxil> [top]`

use victory_shader::{Container, FourCC};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("a .cdxil file");
    let top: usize = args.next().and_then(|t| t.parse().ok()).unwrap_or(40);
    let bytes = std::fs::read(&path).expect("read");
    let container = Container::parse(&bytes).expect("container");
    let part = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC)).expect("DXIL part");
    let programs = victory_shader::native_programs(part.data).expect("native programs");
    for p in &programs {
        let insts = victory_shader::gfx10::decode(&p.code).expect("decode");
        let mut counts = std::collections::BTreeMap::<&str, usize>::new();
        for i in &insts {
            *counts.entry(i.name().unwrap_or("?")).or_default() += 1;
        }
        let mut sorted: Vec<_> = counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        println!(
            "{:?} wave{} VGPRs {}: {} instructions, {} bytes",
            p.stage,
            if p.wave64 { 64 } else { 32 },
            p.vgprs,
            insts.len(),
            p.code.len()
        );
        for (name, n) in sorted.iter().take(top) {
            println!("{n:>8} {name}");
        }
    }
}
