mod canvas;
mod editor;
mod jobs;
mod settings;
mod timeline;
mod ui;

use clap::Parser;
use gtk::{glib, prelude::*};
use std::{cell::RefCell, path::PathBuf};

#[derive(Parser)]
#[command(version, about = "Редактор разметки изображений и видео")]
struct Args {
    /// Видео, изображение или папка с изображениями
    input: Option<PathBuf>,
    /// Файл JSON или CVAT XML
    #[arg(long, requires = "input")]
    labels: Option<PathBuf>,
    /// Начальный кадр (с нуля)
    #[arg(long, default_value_t = 0)]
    frame: usize,
}
fn main() -> glib::ExitCode {
    let args = Args::parse();
    let app = gtk::Application::builder()
        .application_id("io.github.label_editor.Editor")
        .flags(gtk::gio::ApplicationFlags::NON_UNIQUE)
        .build();
    let editor = RefCell::new(None::<std::rc::Rc<ui::Ui>>);
    app.connect_activate(move |app| {
        let mut slot = editor.borrow_mut();
        let ui = slot.get_or_insert_with(|| ui::Ui::start(app, &args));
        ui.window.present();
    });
    app.run_with_args(&["label-editor"])
}
