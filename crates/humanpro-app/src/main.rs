use std::path::PathBuf;

use eframe::egui;
use humanpro_core::{process_rgba8, EditSettings};
use image::RgbaImage;

struct HumanProApp {
    source: Option<RgbaImage>,
    source_path: Option<PathBuf>,
    preview: Option<egui::TextureHandle>,
    settings: EditSettings,
    status: String,
}

impl Default for HumanProApp {
    fn default() -> Self {
        Self {
            source: None,
            source_path: None,
            preview: None,
            settings: EditSettings::default(),
            status: "Open a photo to begin.".to_owned(),
        }
    }
}

impl HumanProApp {
    fn open_photo(&mut self, ctx: &egui::Context) {
        let selected = rfd::FileDialog::new()
            .add_filter(
                "Raster images",
                &["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            )
            .pick_file();
        let Some(path) = selected else {
            return;
        };

        match image::open(&path) {
            Ok(image) => {
                self.source = Some(image.to_rgba8());
                self.source_path = Some(path.clone());
                self.settings = EditSettings::default();
                self.refresh_preview(ctx);
                self.status = format!("Loaded {}", path.display());
            }
            Err(error) => self.status = format!("Could not open image: {error}"),
        }
    }

    fn refresh_preview(&mut self, ctx: &egui::Context) {
        let Some(source) = self.source.as_ref() else {
            self.preview = None;
            return;
        };
        let rendered = process_rgba8(source, self.settings);
        let size = [rendered.width() as usize, rendered.height() as usize];
        let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rendered.as_raw());
        self.preview = Some(ctx.load_texture(
            "humanpro-preview",
            color_image,
            egui::TextureOptions::LINEAR,
        ));
    }

    fn export_photo(&mut self) {
        let Some(source) = self.source.as_ref() else {
            return;
        };
        let default_name = self
            .source_path
            .as_ref()
            .and_then(|path| path.file_stem())
            .and_then(|name| name.to_str())
            .map(|name| format!("{name}-humanpro.png"))
            .unwrap_or_else(|| "humanpro-export.png".to_owned());

        let selected = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("PNG image", &["png"])
            .add_filter("JPEG image", &["jpg", "jpeg"])
            .save_file();
        let Some(path) = selected else {
            return;
        };

        let rendered = process_rgba8(source, self.settings);
        match image::DynamicImage::ImageRgba8(rendered).save(&path) {
            Ok(()) => self.status = format!("Exported {}", path.display()),
            Err(error) => self.status = format!("Export failed: {error}"),
        }
    }
}

impl eframe::App for HumanProApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut render_changed = false;

        egui::TopBottomPanel::top("top_bar").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("HumanPro");
                ui.separator();
                if ui.button("Open photo").clicked() {
                    self.open_photo(ctx);
                }
                if ui
                    .add_enabled(self.source.is_some(), egui::Button::new("Export"))
                    .clicked()
                {
                    self.export_photo();
                }
                if ui
                    .add_enabled(self.source.is_some(), egui::Button::new("Reset"))
                    .clicked()
                {
                    self.settings = EditSettings::default();
                    render_changed = true;
                }
                ui.separator();
                ui.label(&self.status);
            });
        });

        egui::SidePanel::left("adjustments")
            .resizable(false)
            .default_width(220.0)
            .show(ctx, |ui| {
                ui.heading("Basic adjustments");
                ui.add_space(8.0);
                ui.label("Exposure");
                render_changed |= ui
                    .add(
                        egui::Slider::new(&mut self.settings.exposure_ev, -4.0..=4.0)
                            .suffix(" EV"),
                    )
                    .changed();
                ui.add_space(8.0);
                ui.label("Contrast");
                render_changed |= ui
                    .add(egui::Slider::new(&mut self.settings.contrast, -1.0..=1.0))
                    .changed();
                ui.add_space(8.0);
                ui.label("Saturation");
                render_changed |= ui
                    .add(egui::Slider::new(&mut self.settings.saturation, -1.0..=1.0))
                    .changed();
                ui.add_space(16.0);
                ui.label("Edits are re-rendered from the original image.");
            });

        if render_changed {
            self.refresh_preview(ctx);
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(texture) = self.preview.as_ref() {
                let available = ui.available_size();
                let image_size = texture.size_vec2();
                let scale = (available.x / image_size.x)
                    .min(available.y / image_size.y)
                    .min(1.0);
                let display_size = image_size * scale.max(0.01);
                ui.centered_and_justified(|ui| {
                    ui.image((texture.id(), display_size));
                });
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("Open a raster photo to start editing.");
                });
            }
        });
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "HumanPro",
        options,
        Box::new(|_creation_context| Ok(Box::new(HumanProApp::default()))),
    )
}
