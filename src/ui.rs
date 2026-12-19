use crate::{
    Args,
    canvas::{self, View},
    editor::Document,
    settings::{self, Settings},
    timeline::{self, Timeline},
};
use anyhow::{Context, Result, ensure};
use gtk::{
    Orientation::{Horizontal, Vertical},
    gdk, gio, glib,
    prelude::*,
};
use label_editor::{formats, model::*};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

pub struct Ui {
    pub window: gtk::ApplicationWindow,
    pub doc: RefCell<Option<Document>>,
    pub settings: RefCell<Settings>,
    pub view: RefCell<View>,
    pub canvas: gtk::DrawingArea,
    pub crosshair: gtk::DrawingArea,
    pub pointer: Cell<Option<(f64, f64)>>,
    pub timeline: RefCell<Timeline>,
    pub ruler: gtk::DrawingArea,
    pub tool: Cell<&'static str>,
    pub buttons: HashMap<&'static str, gtk::Button>,
    pub model: gtk::Entry,
    pub models: gtk::DropDown,
    pub detector_classes: gtk::Entry,
    pub new_class: gtk::DropDown,
    pub conf: gtk::SpinButton,
    pub imgsz: gtk::SpinButton,
    pub replace: gtk::CheckButton,
    pub all: gtk::CheckButton,
    pub status: gtk::Label,
    pub progress: gtk::ProgressBar,
    pub cancel: RefCell<Option<Arc<AtomicBool>>>,
    pub presets: Vec<settings::Preset>,
    props: gtk::Box,
    coords: [gtk::Entry; 4],
    label: gtk::DropDown,
    track_id: gtk::Entry,
    info: gtk::Label,
    objects: gtk::Box,
    title: gtk::Label,
    position: gtk::Label,
    speed: gtk::DropDown,
    repeat: gtk::CheckButton,
    playing: Cell<bool>,
    last: Cell<Instant>,
}
pub fn row() -> gtk::Box {
    gtk::Box::new(Horizontal, 6)
}
pub fn col() -> gtk::Box {
    gtk::Box::new(Vertical, 6)
}
pub fn text(s: &str) -> gtk::Label {
    gtk::Label::builder().label(s).xalign(0.).build()
}
fn heading(s: &str) -> gtk::Label {
    let l = text(s);
    l.add_css_class("heading");
    l
}
pub fn field(s: &str, n: i32) -> gtk::Entry {
    gtk::Entry::builder()
        .text(s)
        .width_chars(n)
        .max_width_chars(n)
        .hexpand(true)
        .build()
}
fn scrolled(w: &gtk::Box, width: i32) -> gtk::ScrolledWindow {
    gtk::ScrolledWindow::builder()
        .child(w)
        .min_content_width(width)
        .vexpand(true)
        .build()
}
fn split(orientation: gtk::Orientation, fixed_start: bool) -> gtk::Paned {
    gtk::Paned::builder()
        .orientation(orientation)
        .wide_handle(true)
        .resize_start_child(!fixed_start)
        .resize_end_child(fixed_start)
        .shrink_start_child(fixed_start)
        .shrink_end_child(!fixed_start)
        .build()
}
pub fn selected_class(dropdown: &gtk::DropDown) -> Option<glib::GString> {
    Some(
        dropdown
            .selected_item()?
            .downcast::<gtk::StringObject>()
            .ok()?
            .string(),
    )
}
pub fn spin(min: f64, max: f64, step: f64, value: f64) -> gtk::SpinButton {
    let s = gtk::SpinButton::with_range(min, max, step);
    s.set_value(value);
    s
}
fn add(
    parent: &gtk::Box,
    map: &mut HashMap<&'static str, gtk::Button>,
    options: &[(&'static str, &str)],
) {
    for &(id, title) in options {
        let b = gtk::Button::with_label(title);
        b.set_focus_on_click(false);
        if matches!(id, "app.save" | "nn.full_frame" | "apply") {
            b.add_css_class("suggested-action");
        }
        parent.append(&b);
        map.insert(id, b);
    }
}
pub fn error(w: &gtk::ApplicationWindow, msg: impl ToString) {
    gtk::AlertDialog::builder()
        .message(msg.to_string())
        .build()
        .show(Some(w));
}
pub fn confirm(w: &gtk::ApplicationWindow, msg: &str, yes: impl FnOnce() + 'static) {
    gtk::AlertDialog::builder()
        .message(msg)
        .buttons(["Отмена", "Продолжить"])
        .cancel_button(0)
        .build()
        .choose(Some(w), None::<&gio::Cancellable>, move |r| {
            if matches!(r, Ok(1)) {
                yes()
            }
        });
}
impl Ui {
    pub fn start(app: &gtk::Application, args: &Args) -> Rc<Self> {
        let window = gtk::ApplicationWindow::builder()
            .application(app)
            .title("Label Editor")
            .default_width(1330)
            .default_height(850)
            .build();
        let css = gtk::CssProvider::new();
        css.load_from_data(include_str!("style.css"));
        gtk::style_context_add_provider_for_display(
            &WidgetExt::display(&window),
            &css,
            gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
        let root = col();
        root.add_css_class("editor");
        window.set_child(Some(&root));
        let mut buttons = HashMap::new();
        let top = col();
        top.add_css_class("panel");
        root.append(&top);
        let bar = row();
        top.append(&bar);
        add(
            &bar,
            &mut buttons,
            &[
                ("app.open_file", "Открыть файл"),
                ("app.open_folder", "Папку"),
                ("app.load_labels", "Разметка…"),
                ("app.save", "Сохранить"),
                ("app.save_as", "Сохранить как…"),
                ("app.undo", "↶"),
                ("app.redo", "↷"),
            ],
        );
        let title = text("");
        title.set_ellipsize(gtk::pango::EllipsizeMode::Middle);
        title.set_hexpand(true);
        bar.append(&title);
        add(
            &bar,
            &mut buttons,
            &[("app.settings", "Настройки"), ("app.help", "?")],
        );
        let params = row();
        top.append(&params);
        params.append(&text("YOLO"));
        let presets = settings::presets();
        let model = field(&presets[2].path, 24);
        let names = presets.iter().map(|p| p.name.as_str()).collect::<Vec<_>>();
        let models = gtk::DropDown::from_strings(&names);
        models.set_selected(2);
        params.append(&models);
        params.append(&model);
        let conf = spin(0., 1., 0.01, 0.10);
        let imgsz = spin(32., 16384., 32., 1280.);
        let detector_classes = field("bird", 12);
        params.append(&text("conf"));
        params.append(&conf);
        params.append(&text("imgsz"));
        params.append(&imgsz);
        params.append(&text("Фильтр YOLO"));
        params.append(&detector_classes);
        let workspace = split(Vertical, false);
        workspace.set_vexpand(true);
        root.append(&workspace);
        let main = split(Horizontal, true);
        workspace.set_start_child(Some(&main));
        let center = split(Horizontal, false);
        main.set_end_child(Some(&center));
        let left = col();
        left.add_css_class("panel");
        main.set_start_child(Some(&scrolled(&left, 228)));
        left.append(&heading("Инструмент"));
        add(
            &left,
            &mut buttons,
            &[
                ("tool.select", "Выбор / правка"),
                ("tool.new", "Новый бокс"),
                ("tool.into_track", "Бокс в трек"),
                ("tool.region_into_track", "Область → в треки"),
                ("tool.region_new_track", "Область → новые треки"),
            ],
        );
        left.append(&heading("Нейросеть"));
        add(
            &left,
            &mut buttons,
            &[
                ("nn.full_frame", "Весь кадр → NN"),
                ("nn.full_video", "Разметить всё видео…"),
            ],
        );
        let replace = gtk::CheckButton::with_label("Заменять в области");
        replace.set_active(true);
        left.append(&replace);
        let all = gtk::CheckButton::with_label("Всё видео (SAM)");
        left.append(&all);
        add(
            &left,
            &mut buttons,
            &[
                ("mask.refine", "Уточнить по маске"),
                ("view.fit", "Вписать кадр"),
            ],
        );
        left.append(&heading("Трек"));
        add(
            &left,
            &mut buttons,
            &[
                ("track.prolong_prev", "← Продлить"),
                ("track.prolong_next", "Продлить →"),
                ("track.fill_gaps", "Заполнить пропуски"),
                ("box.delete", "Удалить бокс"),
                ("track.delete", "Удалить трек"),
            ],
        );
        let canvas = gtk::DrawingArea::builder()
            .hexpand(true)
            .vexpand(true)
            .focusable(true)
            .content_width(280)
            .content_height(180)
            .build();
        let overlay = gtk::Overlay::new();
        overlay.set_child(Some(&canvas));
        let crosshair = gtk::DrawingArea::builder().can_target(false).build();
        overlay.add_overlay(&crosshair);
        center.set_start_child(Some(&overlay));
        let right = col();
        right.add_css_class("panel");
        center.set_end_child(Some(&scrolled(&right, 280)));
        right.append(&heading("Класс новых боксов"));
        let line = row();
        let new_class = gtk::DropDown::from_strings(&[]);
        new_class.set_hexpand(true);
        line.append(&new_class);
        add(&line, &mut buttons, &[("class.create", "+ Класс…")]);
        right.append(&line);
        let info = heading("Свойства");
        info.set_ellipsize(gtk::pango::EllipsizeMode::End);
        right.append(&info);
        let props = col();
        right.append(&props);
        let coords = std::array::from_fn(|_| field("", 6));
        for i in [0, 2] {
            let line = row();
            for j in i..i + 2 {
                line.append(&text(["x1", "y1", "x2", "y2"][j]));
                line.append(&coords[j]);
            }
            props.append(&line);
        }
        let label = gtk::DropDown::from_strings(&[]);
        label.set_hexpand(true);
        let line = row();
        line.append(&text("Класс"));
        line.append(&label);
        props.append(&line);
        add(&props, &mut buttons, &[("apply", "Применить изменения")]);
        let track_id = field("", 8);
        let line = row();
        line.append(&text("ID трека"));
        line.append(&track_id);
        props.append(&line);
        let actions = row();
        props.append(&actions);
        add(
            &actions,
            &mut buttons,
            &[("id.frame", "Этот кадр"), ("id.future", "И следующие")],
        );
        right.append(&heading("На кадре"));
        let objects = col();
        right.append(&objects);
        let ruler = gtk::DrawingArea::builder()
            .content_height(146)
            .hexpand(true)
            .build();
        workspace.set_end_child(Some(&ruler));
        let transport = row();
        transport.add_css_class("panel");
        root.append(&transport);
        add(
            &transport,
            &mut buttons,
            &[
                ("transport.play_pause", "▶"),
                ("nav.step10_prev", "−10"),
                ("nav.step_prev", "−1"),
                ("nav.step_next", "+1"),
                ("nav.step10_next", "+10"),
            ],
        );
        let position = text("");
        position.set_hexpand(true);
        position.set_ellipsize(gtk::pango::EllipsizeMode::End);
        transport.append(&position);
        let speed = gtk::DropDown::from_strings(&["0.25×", "0.5×", "1×", "1.5×", "2×", "4×"]);
        speed.set_selected(2);
        transport.append(&speed);
        let repeat = gtk::CheckButton::with_label("Повтор");
        transport.append(&repeat);
        let bottom = row();
        root.append(&bottom);
        let status = text("Откройте видео, изображение или папку");
        status.set_ellipsize(gtk::pango::EllipsizeMode::End);
        status.set_hexpand(true);
        bottom.append(&status);
        let progress = gtk::ProgressBar::new();
        progress.set_width_request(180);
        progress.set_valign(gtk::Align::Center);
        bottom.append(&progress);
        add(&bottom, &mut buttons, &[("stop", "Остановить")]);
        let ui = Rc::new(Self {
            window,
            doc: RefCell::new(None),
            settings: RefCell::new(Settings::load()),
            view: RefCell::default(),
            canvas,
            crosshair,
            pointer: Cell::new(None),
            timeline: RefCell::default(),
            ruler,
            tool: Cell::new("tool.select"),
            buttons,
            model,
            models,
            detector_classes,
            new_class,
            conf,
            imgsz,
            replace,
            all,
            status,
            progress,
            cancel: RefCell::new(None),
            presets,
            props,
            coords,
            label,
            track_id,
            info,
            objects,
            title,
            position,
            speed,
            repeat,
            playing: Cell::new(false),
            last: Cell::new(Instant::now()),
        });
        ui.connect();
        ui.tooltips();
        ui.refresh(true);
        ui.window.present();
        ui.canvas.grab_focus();
        if let Some(p) = &args.input {
            ui.open(p, args.labels.clone(), args.frame);
        }
        ui
    }
    fn connect(self: &Rc<Self>) {
        for check in [&self.all, &self.replace] {
            let weak = Rc::downgrade(self);
            check.connect_toggled(move |_| {
                if let Some(ui) = weak.upgrade() {
                    ui.mask_and_replace_tips();
                }
            });
        }
        for (&id, b) in &self.buttons {
            let weak = Rc::downgrade(self);
            b.connect_clicked(move |_| {
                if let Some(ui) = weak.upgrade() {
                    ui.action(id);
                }
            });
        }
        for e in &self.coords {
            let weak = Rc::downgrade(self);
            e.connect_activate(move |_| {
                if let Some(ui) = weak.upgrade() {
                    ui.action("apply");
                }
            });
        }
        let weak = Rc::downgrade(self);
        self.models.connect_selected_notify(move |c| {
            if let Some(ui) = weak.upgrade()
                && let Some(p) = ui.presets.get(c.selected() as usize)
            {
                ui.model.set_text(&p.path);
                if let Some(v) = p.conf {
                    ui.conf.set_value(v);
                }
                if let Some(s) = p.imgsz {
                    ui.imgsz.set_value(s as f64);
                }
                if let Some(c) = &p.classes {
                    ui.detector_classes.set_text(c);
                }
            }
        });
        let key = gtk::EventControllerKey::new();
        key.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        key.connect_key_pressed(move |_, k, c, state| {
            if let Some(ui) = weak.upgrade() {
                if GtkWindowExt::focus(&ui.window).is_some_and(|w| {
                    w.is::<gtk::Text>() || w.is::<gtk::Entry>() || w.is::<gtk::SpinButton>()
                }) {
                    if k == gdk::Key::Escape {
                        ui.canvas.grab_focus();
                        return glib::Propagation::Stop;
                    }
                    return glib::Propagation::Proceed;
                }
                let id = ui.settings.borrow().action(k, c, state);
                if let Some(id) = id {
                    ui.action(id);
                    return glib::Propagation::Stop;
                }
            }
            glib::Propagation::Proceed
        });
        self.window.add_controller(key);
        let weak = Rc::downgrade(self);
        self.window.connect_close_request(move |w| {
            if let Some(ui) = weak.upgrade() {
                if ui.busy() {
                    ui.stop();
                    ui.status.set_text("Подождите завершения операции");
                    return glib::Propagation::Stop;
                }
                if ui.dirty() {
                    let win = w.clone();
                    confirm(
                        w,
                        "Закрыть без сохранения изменений?",
                        move || {
                            ui.doc.replace(None);
                            win.close();
                        },
                    );
                    return glib::Propagation::Stop;
                }
                ui.doc.replace(None);
            }
            glib::Propagation::Proceed
        });
        canvas::connect(self);
        timeline::connect(self);
        let weak = Rc::downgrade(self);
        glib::timeout_add_local(Duration::from_millis(12), move || {
            let Some(ui) = weak.upgrade() else {
                return glib::ControlFlow::Break;
            };
            ui.tick();
            glib::ControlFlow::Continue
        });
    }
    fn mask_and_replace_tips(&self) {
        self.replace.set_tooltip_text(Some(if self.replace.is_active() {
            "Сейчас старые боксы в области заменяются результатами YOLO.\nСнимите флажок, чтобы сохранить их и добавить только непересекающиеся боксы."
        } else {
            "Сейчас старые боксы сохраняются. Новые добавляются без перекрытий.\nВключите, чтобы заменить разметку в области."
        }));
        let scope = if self.all.is_sensitive() && self.all.is_active() {
            "Уточнить границы всех боксов видео."
        } else {
            "Уточнить границы выбранного бокса."
        };
        let s = self.settings.borrow();
        self.buttons["mask.refine"].set_tooltip_text(Some(&format!(
            "{}\n{scope} Модель: {}.",
            s.tooltip("mask.refine").unwrap(),
            s.mask
        )));
    }
    fn tooltips(&self) {
        for (&id, b) in &self.buttons {
            b.set_tooltip_text(self.settings.borrow().tooltip(id).as_deref());
        }
        self.models.set_tooltip_text(Some(
            "Выбрать модель YOLO или сохранённый набор параметров.",
        ));
        self.model.set_tooltip_text(Some("Имя или путь к весам YOLO.\nСвои модели можно положить в ~/.config/label-editor/models/."));
        self.conf.set_tooltip_text(Some("Порог уверенности детектора.\nЧем ниже порог, тем больше находок и ложных срабатываний."));
        self.imgsz.set_tooltip_text(Some("Разрешение обработки. Увеличьте для мелких объектов.\nПри большем разрешении обработка идёт медленнее."));
        self.detector_classes.set_tooltip_text(Some("Классы YOLO через запятую или all для всех классов.\nЭтот фильтр не меняет класс ручной разметки."));
        self.all.set_tooltip_text(Some(
            "Обработать маски всех боксов видео.\nМодель и устройство выбираются в настройках.",
        ));
        self.mask_and_replace_tips();
        self.speed
            .set_tooltip_text(Some("Скорость воспроизведения видео."));
        self.repeat
            .set_tooltip_text(Some("По окончании воспроизводить с начала."));
        self.new_class.set_tooltip_text(Some(
            "Класс для новых боксов. Чтобы добавить класс, нажмите «+ Класс…».",
        ));
        self.label.set_tooltip_text(Some("Класс выбранного объекта. Нажмите «Применить изменения»,\nчтобы поменять класс у всего трека."));
        self.track_id.set_tooltip_text(Some(
            "Введите ID и выберите, какие кадры перенести в этот трек.",
        ));
        for (e, edge) in self
            .coords
            .iter()
            .zip(["Левая", "Верхняя", "Правая", "Нижняя"])
        {
            e.set_tooltip_text(Some(&format!(
                "{edge} граница бокса в пикселях. Enter — применить изменения."
            )));
        }
        self.ruler.set_tooltip_text(Some("Щелчок — перейти к кадру, на дорожке — также выбрать трек.\nКолесо — кадры, Alt — масштаб, Shift — дорожки.\nCtrl при перетаскивании — без привязки. Двойной щелчок по шкале — сброс масштаба."));
    }
    pub fn busy(&self) -> bool {
        self.cancel.borrow().is_some()
    }
    fn dirty(&self) -> bool {
        self.doc.borrow().as_ref().is_some_and(Document::dirty)
    }
    pub fn pause(&self) {
        if self.playing.replace(false) {
            self.buttons["transport.play_pause"].set_label("▶");
        }
    }
    fn stop(&self) {
        if let Some(flag) = self.cancel.borrow().as_ref() {
            flag.store(true, Ordering::Relaxed);
        }
    }
    fn tick(self: &Rc<Self>) {
        let mut doc = self.doc.borrow_mut();
        let Some(d) = doc.as_mut() else { return };
        match d.poll() {
            Ok(true) => {
                if d.media.video {
                    self.timeline.borrow_mut().follow(d.current.frame, &d.times);
                } else {
                    d.current.selected = None;
                    self.view.replace(Default::default());
                }
                drop(doc);
                self.refresh(false);
                return;
            }
            Ok(false) => {}
            Err(e) => {
                self.pause();
                self.status.set_text(&e.to_string());
            }
        }
        if self.playing.get() && d.pixbuf.is_some() && d.pending.is_none() {
            let speed = [0.25, 0.5, 1., 1.5, 2., 4.][self.speed.selected() as usize];
            let n = d.current.frame + 1;
            let interval = Duration::from_secs_f64((d.times.time(n) - d.times.time(n - 1)) / speed);
            let elapsed = self.last.get().elapsed();
            if elapsed >= interval {
                // Keep the fractional timer remainder, but don't catch up after a long stall.
                self.last.set(if elapsed > interval * 2 {
                    Instant::now()
                } else {
                    self.last.get() + interval
                });
                let end = d.media.frames;
                drop(doc);
                if n < end {
                    self.seek(n);
                } else if self.repeat.is_active() {
                    self.seek(0);
                } else {
                    self.pause();
                }
            }
        }
    }
    fn open(self: &Rc<Self>, path: &Path, labels: Option<PathBuf>, frame: usize) {
        match Document::open(path, labels, frame) {
            Ok(d) => {
                self.status.set_text(&format!(
                    "{} кадров  ·  {:.2} fps  ·  {} объектов",
                    d.media.frames,
                    d.media.fps,
                    d.current.data.tracks.len()
                ));
                self.title.set_text(&d.media.path.display().to_string());
                self.new_class.set_selected(gtk::INVALID_LIST_POSITION);
                self.doc.replace(Some(d));
                self.tool.set("tool.select");
                self.timeline.replace(Default::default());
                self.view.replace(Default::default());
                self.refresh(true);
            }
            Err(e) => error(&self.window, format!("{e:#}")),
        }
    }
    pub fn seek(self: &Rc<Self>, frame: usize) {
        if self.busy() {
            return;
        }
        if let Some(d) = self.doc.borrow_mut().as_mut() {
            let index = frame.min(d.media.frames - 1);
            if index == d.target() && d.pixbuf.is_some() {
                return;
            }
            d.request(index);
        }
        self.view.borrow_mut().cancel();
    }
    pub fn select(self: &Rc<Self>, id: Option<u64>) {
        if self.busy() {
            return;
        }
        if let Some(d) = self.doc.borrow_mut().as_mut() {
            d.current.selected = id;
        }
        self.refresh(false);
    }
    pub fn edit(self: &Rc<Self>, f: impl FnOnce(&mut Annotations, usize, &mut Option<u64>)) {
        self.pause();
        if let Some(d) = self.doc.borrow_mut().as_mut() {
            d.edit(f);
        }
        self.refresh(true);
    }
    pub fn refresh(self: &Rc<Self>, changed: bool) {
        let doc = self.doc.borrow();
        let d = doc.as_ref();
        let video = d.is_some_and(|d| d.media.video);
        let busy = self.busy();
        let selected = d.and_then(Document::selected);
        let ann = d.and_then(Document::selected_box);
        self.props.set_sensitive(!busy && ann.is_some());
        self.new_class
            .set_sensitive(!busy && d.is_some_and(|d| !d.current.data.classes.is_empty()));
        self.track_id.set_sensitive(video);
        if self.all.is_sensitive() != video {
            self.all.set_sensitive(video);
            self.mask_and_replace_tips();
        }
        self.ruler.set_visible(video);
        self.progress.set_visible(busy);
        self.window.set_title(Some(if self.dirty() {
            "● Label Editor"
        } else {
            "Label Editor"
        }));
        for (&id, b) in &self.buttons {
            let enabled = match id {
                "stop" => busy,
                "app.open_file" | "app.open_folder" | "app.settings" | "app.help" => !busy,
                _ if busy || d.is_none() => false,
                "app.undo" => d.is_some_and(|d| !d.undo.is_empty()),
                "app.redo" => d.is_some_and(|d| !d.redo.is_empty()),
                "track.delete" | "track.fill_gaps" | "tool.into_track" => {
                    video && selected.is_some()
                }
                "id.frame" | "id.future" | "track.prolong_prev" | "track.prolong_next" => {
                    video && ann.is_some()
                }
                "box.delete" | "apply" => ann.is_some(),
                "nn.full_video" => video,
                _ => true,
            };
            b.set_sensitive(enabled);
            if id == self.tool.get() {
                b.add_css_class("active-tool");
            } else {
                b.remove_css_class("active-tool");
            }
        }
        self.canvas.queue_draw();
        self.crosshair.queue_draw();
        self.ruler.queue_draw();
        let Some(d) = d else { return };
        let f = d.current.frame;
        if changed {
            self.timeline.borrow_mut().build(d);
            let names = &d.current.data.classes;
            let previous = selected_class(&self.new_class);
            let index = names
                .iter()
                .position(|name| Some(name.as_str()) == previous.as_deref());
            let model = gtk::StringList::new(&names.iter().map(String::as_str).collect::<Vec<_>>());
            self.new_class.set_model(Some(&model));
            self.label.set_model(Some(&model));
            if !names.is_empty() {
                self.new_class.set_selected(index.unwrap_or(0) as u32);
            }
        }
        let name = if video {
            let t = d.times.time(f);
            format!("{:02}:{:06.3}", (t / 60.) as u32, t % 60.)
        } else {
            d.media.images[f].name.clone()
        };
        let (w, h) = d.size();
        self.position.set_text(&format!(
            "{} / {}   ·   {name}   ·   {w} × {h}",
            f + 1,
            d.media.frames
        ));
        self.info.set_text(&selected.map_or_else(
            || "Свойства".into(),
            |(id, t)| format!("{} #{id}  ·  {} кадр.", t.label, t.boxes.len()),
        ));
        self.label.set_selected(
            selected
                .and_then(|(_, t)| {
                    d.current
                        .data
                        .classes
                        .iter()
                        .position(|name| *name == t.label)
                })
                .map_or(gtk::INVALID_LIST_POSITION, |i| i as u32),
        );
        self.track_id
            .set_text(&selected.map_or_else(String::new, |(id, _)| id.to_string()));
        for (i, e) in self.coords.iter().enumerate() {
            e.set_text(&ann.map_or_else(String::new, |a| {
                let r = a.rect;
                format!("{:.2}", [r.x1, r.y1, r.x2, r.y2][i])
            }));
        }
        // Keep the same rows during playback when only the confidence changes.
        let mut row = self.objects.first_child();
        for (id, label, a) in d.current.data.at(f) {
            let prefix = format!("#{id}   {label}   ");
            let title = format!("{prefix}{:.2}", a.score);
            let b = if let Some(b) = row.as_ref().and_then(|w| w.downcast_ref::<gtk::Button>())
                && let Some(old) = b.label()
                && old.starts_with(&prefix)
            {
                if old.as_str() != title {
                    b.set_label(&title);
                }
                let b = b.clone();
                row = b.next_sibling();
                b
            } else {
                let b = gtk::Button::with_label(&title);
                b.set_tooltip_text(Some(&format!("Выбрать {label} #{id} на текущем кадре")));
                b.set_focus_on_click(false);
                let weak = Rc::downgrade(self);
                b.connect_clicked(move |_| {
                    if let Some(ui) = weak.upgrade() {
                        ui.pause();
                        ui.select(Some(id));
                        ui.canvas.grab_focus();
                    }
                });
                if let Some(next) = &row {
                    self.objects
                        .insert_child_after(&b, next.prev_sibling().as_ref());
                } else {
                    self.objects.append(&b);
                }
                b
            };
            if d.current.selected == Some(id) {
                b.add_css_class("active-tool");
            } else {
                b.remove_css_class("active-tool");
            }
        }
        while let Some(widget) = row {
            row = widget.next_sibling();
            self.objects.remove(&widget);
        }
    }
    fn class_dialog(self: &Rc<Self>) {
        let dialog = gtk::Window::builder()
            .transient_for(&self.window)
            .modal(true)
            .destroy_with_parent(true)
            .title("Новый класс")
            .default_width(360)
            .build();
        let body = col();
        body.add_css_class("panel");
        dialog.set_child(Some(&body));
        body.append(&heading("Название класса"));
        let name = field("", 24);
        name.set_placeholder_text(Some("Например, чайка"));
        name.set_activates_default(true);
        body.append(&name);
        let warning = text("");
        body.append(&warning);
        let buttons = row();
        buttons.set_halign(gtk::Align::End);
        let cancel = gtk::Button::with_label("Отмена");
        let create = gtk::Button::with_label("Создать");
        create.add_css_class("suggested-action");
        buttons.append(&cancel);
        buttons.append(&create);
        body.append(&buttons);
        dialog.set_default_widget(Some(&create));
        let win = dialog.downgrade();
        cancel.connect_clicked(move |_| {
            if let Some(win) = win.upgrade() {
                win.close();
            }
        });
        let ui = self.clone();
        let win = dialog.downgrade();
        create.connect_clicked(move |_| {
            let value = name.text();
            let label = value.trim();
            if label.is_empty() || label.chars().any(char::is_control) {
                warning.set_text("Введите название в одну строку.");
                return;
            }
            let doc = ui.doc.borrow();
            let Some(d) = doc.as_ref() else { return };
            let classes = &d.current.data.classes;
            if classes.iter().any(|c| c == label) {
                warning.set_text("Такой класс уже есть в списке.");
                return;
            }
            let index = classes.len() as u32;
            drop(doc);
            ui.edit(|a, _, _| a.ensure_class(label));
            ui.new_class.set_selected(index);
            if ui.props.is_sensitive() {
                ui.label.set_selected(index);
            }
            if let Some(win) = win.upgrade() {
                win.close();
            }
            ui.canvas.grab_focus();
        });
        dialog.present();
    }
    fn choose(self: &Rc<Self>, id: &'static str) {
        let dialog = gtk::FileDialog::builder()
            .title(self.buttons[id].label().unwrap_or_default())
            .build();
        let ui = self.clone();
        let done = move |result: std::result::Result<gio::File, glib::Error>| {
            let Some(path) = result.ok().and_then(|f| f.path()) else {
                return;
            };
            let apply = move |ui: Rc<Self>| match id {
                "app.save_as" => ui.save(path),
                "app.load_labels" => {
                    let loaded = ui
                        .doc
                        .borrow()
                        .as_ref()
                        .map(|d| formats::load(&path, &d.media));
                    match loaded {
                        Some(Ok(data)) => {
                            ui.new_class.set_selected(gtk::INVALID_LIST_POSITION);
                            ui.doc
                                .borrow_mut()
                                .as_mut()
                                .unwrap()
                                .replace(data, formats::root(&path));
                            ui.refresh(true);
                            ui.status.set_text("Разметка загружена");
                        }
                        Some(Err(e)) => error(&ui.window, e),
                        None => {}
                    }
                }
                _ => ui.open(&path, None, 0),
            };
            if id != "app.save_as"
                && (ui.dirty()
                    || id == "app.load_labels"
                        && ui
                            .doc
                            .borrow()
                            .as_ref()
                            .is_some_and(|d| !d.current.data.tracks.is_empty()))
            {
                let w = ui.window.clone();
                confirm(
                    &w,
                    "Заменить текущую разметку без сохранения?",
                    move || apply(ui),
                );
            } else {
                apply(ui);
            }
        };
        if matches!(id, "app.open_folder" | "app.save_as") {
            dialog.select_folder(Some(&self.window), None::<&gio::Cancellable>, done);
        } else {
            dialog.open(Some(&self.window), None::<&gio::Cancellable>, done);
        }
    }
    fn save(self: &Rc<Self>, out: PathBuf) {
        if let Some(d) = self.doc.borrow_mut().as_mut() {
            match formats::save(&out, &d.media, &d.current.data, &Default::default()) {
                Ok(()) => {
                    self.status
                        .set_text(&format!("Сохранено: {}", out.display()));
                    d.mark_saved(out);
                }
                Err(e) => error(&self.window, format!("{e:#}")),
            }
        }
        self.refresh(false);
    }
    fn apply(self: &Rc<Self>) -> Result<()> {
        let mut c = [0.; 4];
        for (v, e) in c.iter_mut().zip(&self.coords) {
            *v = e
                .text()
                .trim()
                .replace(',', ".")
                .parse::<f64>()
                .context("Проверьте координаты")?;
        }
        let label = selected_class(&self.label).context("Выберите класс")?;
        let [x1, y1, x2, y2] = c;
        ensure!(
            c.iter().all(|v| v.is_finite()) && x2 > x1 && y2 > y1,
            "Некорректные границы бокса"
        );
        let (w, h) = self.doc.borrow().as_ref().unwrap().size();
        let rect = Rect { x1, y1, x2, y2 }.clipped(w, h);
        self.edit(|data, f, s| {
            if let Some(id) = *s {
                let mut a = data.tracks[&id].boxes[&f];
                a.rect = rect;
                a.interpolated = false;
                data.put(id, f, &label, a);
            }
        });
        Ok(())
    }
    pub fn action(self: &Rc<Self>, id: &'static str) {
        if id == "stop" {
            self.stop();
            return;
        }
        if self.busy() || self.buttons.get(id).is_some_and(|b| !b.is_sensitive()) {
            return;
        }
        self.canvas.grab_focus();
        let playing = self.playing.get();
        self.pause();
        if matches!(id, "app.help" | "app.settings") {
            let ui = self.clone();
            settings::show(
                &self.window,
                &self.settings.borrow(),
                id == "app.help",
                move |s| {
                    ui.settings.replace(s);
                    ui.tooltips();
                    ui.refresh(true);
                },
            );
            return;
        }
        if matches!(
            id,
            "app.open_file" | "app.open_folder" | "app.load_labels" | "app.save_as"
        ) {
            self.choose(id);
            return;
        }
        let doc = self.doc.borrow();
        let Some(d) = doc.as_ref() else { return };
        let f = d.current.frame;
        let target = d.target();
        let sel = d.current.selected;
        let ann = d.selected_box();
        let video = d.media.video;
        let out = d.out.clone();
        let (w, h) = d.size();
        drop(doc);
        match id {
            "app.save" => self.save(out),
            "class.create" => self.class_dialog(),
            "app.undo" | "app.redo" => {
                self.doc
                    .borrow_mut()
                    .as_mut()
                    .unwrap()
                    .restore(id == "app.redo");
                self.refresh(true);
            }
            "selection.clear" => {
                if !self.view.borrow_mut().cancel()
                    && self.tool.replace("tool.select") == "tool.select"
                {
                    self.select(None);
                }
                self.refresh(false);
            }
            "view.fit" => {
                self.view.replace(Default::default());
                self.canvas.queue_draw();
                self.crosshair.queue_draw();
            }
            "transport.play_pause" => {
                if !playing {
                    self.playing.set(true);
                    self.last.set(Instant::now());
                    self.buttons[id].set_label("Ⅱ");
                }
            }
            "nav.first" => self.seek(0),
            "nav.last" => self.seek(usize::MAX),
            "nav.step_prev" => self.seek(target.saturating_sub(1)),
            "nav.step_next" => self.seek(target + 1),
            "nav.step10_prev" => self.seek(target.saturating_sub(10)),
            "nav.step10_next" => self.seek(target + 10),
            "apply" => {
                if let Err(e) = self.apply() {
                    error(&self.window, e);
                }
            }
            "track.id_edit" if video && ann.is_some() => {
                self.track_id.grab_focus();
                self.track_id.select_region(0, -1);
            }
            "id.frame" | "id.future" => {
                let Ok(new) = self.track_id.text().trim().parse::<u64>() else {
                    error(&self.window, "Нужен целый неотрицательный ID");
                    return;
                };
                let Some(old) = sel else { return };
                if new == old {
                    return;
                }
                let ui = self.clone();
                let change = move || {
                    ui.edit(|a, f, s| {
                        a.reassign(old, new, f, id == "id.future");
                        *s = Some(new);
                    })
                };
                if self
                    .doc
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .current
                    .data
                    .tracks
                    .contains_key(&new)
                {
                    confirm(
                        &self.window,
                        &format!(
                            "Объединить с треком #{new}? Боксы на совпадающих кадрах будут заменены."
                        ),
                        change,
                    );
                } else {
                    change();
                }
            }
            "box.delete" => self.edit(|a, f, s| {
                if let Some(id) = *s {
                    a.remove(id, f);
                }
            }),
            "track.delete" => self.edit(|a, _, s| {
                if let Some(id) = *s {
                    a.tracks.remove(&id);
                }
            }),
            "track.fill_gaps" => self.edit(|a, _, s| {
                if let Some(t) = s.and_then(|id| a.tracks.get_mut(&id)) {
                    t.fill_gaps();
                }
            }),
            "track.prolong_prev" | "track.prolong_next" => {
                if let (Some(t), Some(b)) = (sel, ann) {
                    let n = if id.ends_with("prev") {
                        f.saturating_sub(1)
                    } else {
                        f + 1
                    };
                    if n < self.doc.borrow().as_ref().unwrap().media.frames {
                        self.edit(|a, _, _| {
                            a.tracks.get_mut(&t).unwrap().boxes.entry(n).or_insert(b);
                        });
                        self.seek(n);
                    }
                }
            }
            "nn.full_frame" => {
                self.detect(Rect::between((0., 0.), (w as f64, h as f64)), Target::Auto)
            }
            "nn.full_video" => self.batch_dialog(),
            "mask.refine" => self.refine(),
            _ if id.starts_with("tool.") => {
                self.view.borrow_mut().cancel();
                self.tool.set(id);
                self.refresh(false);
                if id == "tool.new" && selected_class(&self.new_class).is_none() {
                    self.class_dialog();
                }
            }
            _ => {}
        }
    }
}
