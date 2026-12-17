use std::path::PathBuf;

use eframe::egui;
use humanpro_core::{process_rgba8, EditSettings};
use image::RgbaImage;

const IMAGE_FILTERS: &[&str] = &["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"];

struct HumanProApp {
    source: Option<RgbaImage>,
    source_path: Option<PathBuf>,
    preview: Option<egui::TextureHandle>,
    queue: Vec<PathBuf>,
    selected_queue_index: Option<usize>,
    settings: EditSettings,
    compare_before: bool,
    status: String,
}

impl Default for HumanProApp {
    fn default() -> Self {
        Self {
            source: None,
            source_path: None,
            preview: None,
            queue: Vec::new(),
            selected_queue_index: None,
            settings: EditSettings::default(),
            compare_before: false,
            status: "Откройте фотографию, чтобы начать.".to_owned(),
        }
    }
}

impl HumanProApp {
    fn open_photo(&mut self, ctx: &egui::Context) {
        let selected = rfd::FileDialog::new()
            .add_filter("Фотографии", IMAGE_FILTERS)
            .pick_file();
        if let Some(path) = selected {
            self.add_to_queue(path.clone());
            self.load_photo(path, ctx);
        }
    }

    fn add_photos(&mut self) {
        if let Some(paths) = rfd::FileDialog::new()
            .add_filter("Фотографии", IMAGE_FILTERS)
            .pick_files()
        {
            let mut added = 0;
            for path in paths {
                if !self.queue.contains(&path) {
                    self.queue.push(path);
                    added += 1;
                }
            }
            self.status = format!("Добавлено фотографий: {added}");
        }
    }

    fn add_to_queue(&mut self, path: PathBuf) {
        let index = match self.queue.iter().position(|item| item == &path) {
            Some(index) => index,
            None => {
                self.queue.push(path);
                self.queue.len() - 1
            }
        };
        self.selected_queue_index = Some(index);
    }

    fn load_photo(&mut self, path: PathBuf, ctx: &egui::Context) {
        match image::open(&path) {
            Ok(image) => {
                self.source = Some(image.to_rgba8());
                self.source_path = Some(path.clone());
                self.selected_queue_index = self.queue.iter().position(|item| item == &path);
                self.settings = EditSettings::default();
                self.compare_before = false;
                self.refresh_preview(ctx);
                self.status = format!("Открыто: {}", path.display());
            }
            Err(error) => {
                self.status = format!("Не удалось открыть {}: {error}", path.display());
            }
        }
    }

    fn refresh_preview(&mut self, ctx: &egui::Context) {
        let Some(source) = self.source.as_ref() else {
            self.preview = None;
            return;
        };
        let rendered = if self.compare_before {
            source.clone()
        } else {
            process_rgba8(source, self.settings)
        };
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
            .map(|name| format!("{name}_AP.png"))
            .unwrap_or_else(|| "HumanPro-export.png".to_owned());

        let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("PNG", &["png"])
            .add_filter("JPEG", &["jpg", "jpeg"])
            .save_file()
        else {
            return;
        };

        let rendered = process_rgba8(source, self.settings);
        match image::DynamicImage::ImageRgba8(rendered).save(&path) {
            Ok(()) => self.status = format!("Экспортировано: {}", path.display()),
            Err(error) => self.status = format!("Ошибка экспорта: {error}"),
        }
    }

    fn remove_selected(&mut self) {
        let Some(index) = self.selected_queue_index else {
            return;
        };
        if index < self.queue.len() {
            self.queue.remove(index);
        }
        self.selected_queue_index = None;
        self.source = None;
        self.source_path = None;
        self.preview = None;
        self.status = "Фотография удалена из очереди.".to_owned();
    }
}

impl eframe::App for HumanProApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let mut selected_path = None;

        egui::TopBottomPanel::top("main_toolbar")
            .exact_height(58.0)
            .show(ctx, |ui| {
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new("Auto-")
                            .size(23.0)
                            .strong()
                            .color(egui::Color32::from_rgb(240, 240, 240)),
                    );
                    ui.label(
                        egui::RichText::new("Portraits")
                            .size(23.0)
                            .strong()
                            .color(egui::Color32::from_rgb(232, 121, 46)),
                    );
                    ui.separator();
                    if ui.button("Открыть фото").clicked() {
                        self.open_photo(ctx);
                    }
                    ui.add_space(8.0);
                    ui.separator();

                    ui.add_enabled(
                        false,
                        egui::Button::new(egui::RichText::new("AI +").strong()),
                    )
                    .on_hover_text("AI-ретушь будет включена после переноса моделей и проверки качества.");

                    ui.label("Степень ретуши");
                    let mut strength = 80.0_f32;
                    ui.add_enabled(
                        false,
                        egui::Slider::new(&mut strength, 0.0..=100.0).show_value(true),
                    )
                    .on_hover_text("Регулятор станет активен после переноса ABPN и проверки совпадения с контрольной версией.");

                    let compare_label = if self.compare_before { "После" } else { "До / После" };
                    if ui
                        .add_enabled(self.source.is_some(), egui::Button::new(compare_label))
                        .clicked()
                    {
                        self.compare_before = !self.compare_before;
                        self.refresh_preview(ctx);
                    }
                    if ui
                        .add_enabled(self.source.is_some(), egui::Button::new("Экспорт одного фото"))
                        .clicked()
                    {
                        self.export_photo();
                    }
                    ui.add_enabled(false, egui::Button::new("Экспорт всех фото"))
                        .on_hover_text("Пакетный экспорт будет включён после переноса полного AI-пайплайна.");
                });
            });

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
                    ui.label(
                        egui::RichText::new("Откройте фотографию для начала работы")
                            .size(18.0)
                            .color(egui::Color32::from_gray(185)),
                    );
                });
            }
        });

        egui::TopBottomPanel::bottom("queue_and_status")
            .resizable(false)
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("{} ФОТО", self.queue.len()))
                            .size(11.0)
                            .strong()
                            .color(egui::Color32::from_rgb(184, 161, 138)),
                    );
                    if ui.button("Добавить фото").clicked() {
                        self.add_photos();
                    }
                    if ui
                        .add_enabled(
                            self.selected_queue_index.is_some(),
                            egui::Button::new("Убрать"),
                        )
                        .clicked()
                    {
                        self.remove_selected();
                    }
                });

                egui::ScrollArea::horizontal()
                    .max_height(112.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for (index, path) in self.queue.iter().enumerate() {
                                let name = path
                                    .file_name()
                                    .and_then(|value| value.to_str())
                                    .unwrap_or("Фото");
                                let selected = self.selected_queue_index == Some(index);
                                if ui
                                    .selectable_label(selected, format!("▧  {name}"))
                                    .clicked()
                                {
                                    selected_path = Some(path.clone());
                                }
                            }
                        });
                    });
                ui.separator();
                ui.label(&self.status);
            });

        if let Some(path) = selected_path {
            self.load_photo(path, ctx);
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Auto-Portraits")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([980.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Auto-Portraits",
        options,
        Box::new(|_creation_context| Ok(Box::new(HumanProApp::default()))),
    )
}
