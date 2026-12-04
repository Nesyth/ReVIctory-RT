//! One saved title shader (`VICTORY_SHADER_SAVE`'s `.cdxil`) through the translator, its DXIL
//! container written out: for the host compiler's view of a translation offline (RGA, with the
//! `.rs` root signature saved beside the shader). `--wide`, `--wide-all`:
//! [`emit::with_wide_branches`].
//! The translator's switches (`VICTORY_SHADER_OPT`, `VICTORY_LEGACY_MUL`, ...) as in a run.
//!
//! `cargo run --release -p victory-shader --example translate_one -- <in.cdxil> <out.dxil> [--wide|--wide-all]`

use victory_shader::emit;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (input, output) = (&args[0], &args[1]);
    let all = args.iter().any(|a| a == "--wide-all");
    let wide = all || args.iter().any(|a| a == "--wide");
    let bytes = std::fs::read(input).expect("read");
    let run = || emit::translate(&bytes);
    let shader = if wide { emit::with_wide_branches(all, run) } else { run() };
    match shader {
        Ok(s) => {
            std::fs::write(output, &s.dxil).expect("write");
            println!("{} bytes of DXIL container", s.dxil.len());
        }
        Err(e) => {
            eprintln!("does not translate: {e}");
            std::process::exit(1);
        }
    }
}
