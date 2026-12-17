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

#[cfg(test)]
mod tests {
    use agx::{Engine, Preset};
    use image::{Rgb, Rgb32FImage};

    #[test]
    fn bundled_humanpro_presets_parse_and_render() {
        let ids = [
            "fuji_classic",
            "kodak_portra",
            "monochrome",
            "cinematic",
            "wedding",
        ];
        for id in ids {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../presets/agx")
                .join(format!("{id}.toml"));
            let preset = Preset::load_from_file(&path)
                .unwrap_or_else(|error| panic!("{id} preset failed to parse: {error}"));
            let mut image = Rgb32FImage::new(4, 4);
            for pixel in image.pixels_mut() {
                *pixel = Rgb([0.35, 0.22, 0.16]);
            }
            let mut engine = Engine::new(image);
            engine.apply_preset(&preset);
            let result = engine.render();
            assert_eq!(result.image.dimensions(), (4, 4), "{id} render dimensions");
            assert!(result.image.pixels().all(|p| p.0.iter().all(|v| v.is_finite())), "{id} produced non-finite pixels");
        }
    }

    use std::path::Path;
}
