use std::path::Path;

use agx::{decode, Engine, EncodeOptions, Preset};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: humanpro-agx <input-image> <preset.toml> <output-image>".into());
    }

    let input = Path::new(&args[1]);
    let preset_path = Path::new(&args[2]);
    let output = Path::new(&args[3]);

    let image = decode(input)?;
    let preset = Preset::load_from_file(preset_path)?;
    let mut engine = Engine::new(image);
    engine.apply_preset(&preset);
    let rendered = engine.render();
    let options = EncodeOptions::default();
    agx::encode::encode_to_file_with_options(
        &rendered.image,
        output,
        &options,
        None,
    )?;

    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("HumanPro AgX: {error}");
        std::process::exit(1);
    }
}
