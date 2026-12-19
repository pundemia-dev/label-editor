use gtk::{gdk, glib, prelude::*};
use label_editor::inference::MASKS;
use serde_json::{Value, json};
use std::{cell::RefCell, collections::BTreeMap, env, fs, path::PathBuf, rc::Rc};

const KEYS: &[(&str, &str, &str)] = &[
    ("tool.select", "Выбор / правка", "v"),
    ("tool.new", "Новый бокс", "b"),
    ("tool.into_track", "Бокс в выбранный трек", "t"),
    ("tool.region_into_track", "Область → в треки", "r"),
    ("tool.region_new_track", "Область → новые треки", "e"),
    ("nn.full_frame", "Весь кадр → NN", "w"),
    ("nn.full_video", "Разметить всё видео", "shift+w"),
    ("mask.refine", "Уточнить по маске", "q"),
    ("view.fit", "Вписать кадр", "f"),
    ("nav.step_prev", "Предыдущий кадр", "a"),
    ("nav.step_next", "Следующий кадр", "d"),
    ("nav.step10_prev", "Назад на 10 кадров", "shift+a"),
    ("nav.step10_next", "Вперёд на 10 кадров", "shift+d"),
    ("nav.first", "Первый кадр", "shift+z"),
    ("nav.last", "Последний кадр", "shift+c"),
    ("transport.play_pause", "Пуск / пауза", "space"),
    ("box.delete", "Удалить бокс", "x"),
    ("track.delete", "Удалить трек", "shift+x"),
    ("track.prolong_prev", "Продлить назад", "z"),
    ("track.prolong_next", "Продлить вперёд", "c"),
    ("track.fill_gaps", "Заполнить пропуски", "g"),
    ("track.id_edit", "Изменить ID трека", ""),
    (
        "selection.clear",
        "Отменить действие / снять выделение",
        "escape",
    ),
    ("app.undo", "Отменить", "mod+z"),
    ("app.redo", "Повторить", "mod+shift+z"),
    ("app.save", "Сохранить", "mod+s"),
    ("app.save_as", "Сохранить в папку", "mod+shift+s"),
    ("app.open_file", "Открыть файл", "mod+o"),
    ("app.open_folder", "Открыть папку", "mod+shift+o"),
    ("app.load_labels", "Загрузить разметку", "mod+l"),
    ("app.settings", "Настройки", "mod+comma"),
    ("app.help", "Справка", "f1"),
];

type Bindings = BTreeMap<String, String>;
#[derive(Clone)]
pub struct Settings {
    pub mask: String,
    pub device: String,
    bindings: Bindings,
}
fn config() -> PathBuf {
    env::var_os("LABEL_EDITOR_CONFIG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| glib::user_config_dir().join("label-editor"))
}
fn path() -> PathBuf {
    env::var_os("LABEL_EDITOR_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|| config().join("settings.json"))
}
fn read(p: PathBuf) -> Value {
    fs::read(p)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}
fn defaults() -> Bindings {
    KEYS.iter()
        .map(|&(id, _, key)| (id.into(), key.into()))
        .collect()
}
fn display(key: &str) -> String {
    key.replace(
        "mod",
        if cfg!(target_os = "macos") {
            "⌘"
        } else {
            "Ctrl"
        },
    )
    .replace("comma", ",")
    .to_uppercase()
}
fn combination(key: gdk::Key, code: u32, state: gdk::ModifierType) -> String {
    use gdk::ModifierType as M;
    let mut keys = vec![];
    if state.intersects(if cfg!(target_os = "macos") {
        M::META_MASK | M::SUPER_MASK
    } else {
        M::CONTROL_MASK
    }) {
        keys.push("mod");
    }
    if cfg!(target_os = "macos") && state.contains(M::CONTROL_MASK) {
        keys.push("ctrl");
    }
    if state.contains(M::ALT_MASK) {
        keys.push("alt");
    }
    if state.contains(M::SHIFT_MASK) {
        keys.push("shift");
    }
    let latin = gdk::Display::default()
        .and_then(|d| d.map_keycode(code))
        .and_then(|v| {
            v.into_iter().map(|(_, k)| k).find(|k| {
                k.to_unicode().is_some_and(|c| c.is_ascii_lowercase()) || *k == gdk::Key::comma
            })
        });
    let name = latin
        .unwrap_or(key)
        .to_lower()
        .name()
        .unwrap_or_default()
        .to_lowercase();
    keys.push(&name);
    keys.join("+")
}
impl Settings {
    pub fn load() -> Self {
        let v = read(path());
        let mut bindings = defaults();
        for (id, key) in &mut bindings {
            if id != "selection.clear"
                && let Some(s) = v["bindings"][id.as_str()].as_str()
            {
                *key = s.into();
            }
        }
        Self {
            mask: v["masks"]["model"]
                .as_str()
                .or(v["mask_model"].as_str())
                .unwrap_or("MobileSAM")
                .into(),
            device: v["compute"]["device"]
                .as_str()
                .or(v["device"].as_str())
                .unwrap_or("GPU")
                .into(),
            bindings,
        }
    }
    fn save(&self) -> anyhow::Result<()> {
        let p = path();
        let dir = p.parent().unwrap();
        fs::create_dir_all(dir)?;
        let file = tempfile::NamedTempFile::new_in(dir)?;
        serde_json::to_writer_pretty(
            &file,
            &json!({"version":1,"masks":{"model":self.mask},"compute":{"device":self.device},"bindings":self.bindings}),
        )?;
        file.persist(p)?;
        Ok(())
    }
    pub fn action(&self, k: gdk::Key, code: u32, state: gdk::ModifierType) -> Option<&'static str> {
        if k == gdk::Key::Escape {
            return Some("selection.clear");
        }
        let key = combination(k, code, state);
        KEYS.iter()
            .find(|&&(id, _, _)| self.bindings[id] == key)
            .map(|k| k.0)
    }
    pub fn tooltip(&self, id: &str) -> Option<String> {
        let description = match id {
            "app.open_file" => "Открыть видео или отдельное изображение.",
            "app.open_folder" => "Открыть папку с изображениями для покадровой разметки.",
            "app.load_labels" => "Загрузить CVAT XML или JSON для открытого материала.",
            "app.save" => "Записать разметку в текущую папку экспорта.",
            "app.save_as" => "Выбрать другую папку экспорта разметки.",
            "app.undo" => "Отменить последнее изменение разметки.",
            "app.redo" => "Повторить отменённое изменение.",
            "app.settings" => "Изменить горячие клавиши, модель масок и устройство вычислений.",
            "app.help" => "Показать управление мышью и горячие клавиши.",
            "tool.select" => "Перетащите бокс для перемещения или его ручку для изменения размера.",
            "tool.new" => {
                "Нарисуйте бокс с классом из правой панели. В видео он начнёт новый трек."
            }
            "tool.into_track" => "Нарисуйте или замените бокс выбранного трека на текущем кадре.",
            "tool.region_into_track" => {
                "Обведите область для YOLO. Обновятся только совпавшие треки."
            }
            "tool.region_new_track" => "Обведите область для YOLO, чтобы создать новые треки.",
            "nn.full_frame" => "Найти объекты на всём текущем кадре с заданными параметрами YOLO.",
            "nn.full_video" => "Открыть параметры авторазметки и трекинга всего видео.",
            "view.fit" => "Сбросить масштаб и центрировать изображение.",
            "box.delete" => "Удалить выбранный бокс только на текущем кадре.",
            "track.delete" => "Удалить выбранный трек со всех кадров.",
            "track.prolong_prev" => {
                "Скопировать бокс на предыдущий кадр, если там нет бокса трека."
            }
            "track.prolong_next" => "Скопировать бокс на следующий кадр, если там нет бокса трека.",
            "track.fill_gaps" => {
                "Восстановить пропуски между боксами трека линейной интерполяцией."
            }
            "apply" => "Применить координаты к текущему кадру, а класс — ко всему треку.",
            "id.frame" => "Перенести бокс в указанный ID только на текущем кадре.",
            "id.future" => "Перенести в указанный ID текущий и все следующие боксы трека.",
            "class.create" => "Создать класс и добавить его в списки этого проекта.",
            "stop" => "Остановить обработку масок или авторазметку видео.",
            _ => "",
        };
        let Some(&(_, title, _)) = KEYS.iter().find(|k| k.0 == id) else {
            return (!description.is_empty()).then(|| description.into());
        };
        let key = display(&self.bindings[id]);
        let shortcut = if key.is_empty() {
            "Клавиша не назначена".into()
        } else {
            format!("Клавиша: {key}")
        };
        Some(
            [title, description, &shortcut]
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n"),
        )
    }
}

#[derive(serde::Deserialize, Default)]
#[serde(default)]
pub struct Preset {
    pub name: String,
    #[serde(alias = "model")]
    pub path: String,
    pub classes: Option<String>,
    pub conf: Option<f64>,
    pub imgsz: Option<u32>,
}
pub fn presets() -> Vec<Preset> {
    let mut result: Vec<_> = ["n", "s", "m", "l", "x"]
        .into_iter()
        .map(|s| {
            let path = format!("yolo26{s}.pt");
            Preset {
                name: path.clone(),
                path,
                ..Default::default()
            }
        })
        .collect();
    let raw = read(config().join("models.json"));
    if let Some(items) = raw["models"].as_array().or(raw.as_array()) {
        for v in items {
            if let Ok(mut p) = serde_json::from_value::<Preset>(v.clone())
                && !p.path.is_empty()
            {
                let path = config().join(p.path);
                if p.name.is_empty() {
                    p.name = path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into_owned();
                }
                p.path = path.display().to_string();
                result.push(p);
            }
        }
    }
    if let Ok(files) = fs::read_dir(config().join("models")) {
        for file in files.flatten() {
            let p = file.path();
            if p.extension().is_some_and(|e| e == "pt")
                && !result.iter().any(|m| std::path::Path::new(&m.path) == p)
            {
                result.push(Preset {
                    name: file.file_name().to_string_lossy().into_owned(),
                    path: p.display().to_string(),
                    ..Default::default()
                });
            }
        }
    }
    result
}

fn refresh(buttons: &[(String, gtk::Button)], bindings: &Bindings) {
    for (id, b) in buttons {
        let k = &bindings[id];
        b.set_label(
            if k.is_empty() {
                "—".to_owned()
            } else {
                display(k)
            }
            .as_str(),
        );
    }
}
pub fn show(
    parent: &gtk::ApplicationWindow,
    s: &Settings,
    help: bool,
    apply: impl Fn(Settings) + 'static,
) {
    let dialog = gtk::Window::builder()
        .title(if help {
            "Справка"
        } else {
            "Настройки"
        })
        .transient_for(parent)
        .modal(true)
        .default_width(510)
        .default_height(610)
        .build();
    let body = gtk::Box::new(gtk::Orientation::Vertical, 10);
    body.add_css_class("panel");
    dialog.set_child(Some(&body));
    let masks = MASKS.map(|m| m.0);
    let mask = gtk::DropDown::from_strings(&masks);
    mask.set_selected(masks.iter().position(|m| *m == s.mask).unwrap_or(0) as u32);
    let devices = ["GPU", "CPU", "GPU + CPU"];
    let device = gtk::DropDown::from_strings(&devices);
    device.set_selected(devices.iter().position(|d| *d == s.device).unwrap_or(1) as u32);
    if help {
        let hint = gtk::Label::new(Some(
            "ЛКМ — выбор, перемещение и изменение размера. ПКМ или средняя кнопка — панорама. Колесо — масштаб. На таймлайне: линейка — перемотка, Ctrl — без магнита, Shift — дорожки, Alt — масштаб.",
        ));
        hint.set_wrap(true);
        body.append(&hint);
    } else {
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        row.append(&gtk::Label::new(Some("Маска")));
        row.append(&mask);
        row.append(&gtk::Label::new(Some("Вычисления")));
        row.append(&device);
        body.append(&row);
        body.append(&gtk::Label::new(Some(
            "Выберите действие и нажмите сочетание. Backspace — очистить.",
        )));
    }
    let grid = gtk::Grid::builder()
        .row_spacing(4)
        .column_spacing(8)
        .build();
    let scroll = gtk::ScrolledWindow::builder()
        .child(&grid)
        .vexpand(true)
        .build();
    body.append(&scroll);
    let bindings = Rc::new(RefCell::new(s.bindings.clone()));
    let recording = Rc::new(RefCell::new(None::<usize>));
    let buttons = Rc::new(
        KEYS.iter()
            .enumerate()
            .map(|(i, &(id, title, _))| {
                let l = gtk::Label::builder()
                    .label(title)
                    .xalign(0.)
                    .hexpand(true)
                    .build();
                grid.attach(&l, 0, i as i32, 1, 1);
                let b = gtk::Button::new();
                b.set_sensitive(!help && id != "selection.clear");
                b.set_width_request(150);
                grid.attach(&b, 1, i as i32, 1, 1);
                (id.to_string(), b)
            })
            .collect::<Vec<_>>(),
    );
    refresh(&buttons, &bindings.borrow());
    if !help {
        for (i, (_, b)) in buttons.iter().enumerate() {
            let rec = recording.clone();
            let group = Rc::downgrade(&buttons);
            let map = bindings.clone();
            b.connect_clicked(move |b| {
                if let Some(g) = group.upgrade() {
                    refresh(&g, &map.borrow());
                }
                rec.replace(Some(i));
                b.set_label("Нажмите…");
            });
        }
        let controller = gtk::EventControllerKey::new();
        controller.set_propagation_phase(gtk::PropagationPhase::Capture);
        let map = bindings.clone();
        let group = buttons.clone();
        let win = dialog.downgrade();
        let rec = recording.clone();
        controller.connect_key_pressed(move |_, k, c, state| {
            let Some(i) = *rec.borrow() else {
                return glib::Propagation::Proceed;
            };
            if matches!(
                k,
                gdk::Key::Control_L
                    | gdk::Key::Control_R
                    | gdk::Key::Shift_L
                    | gdk::Key::Shift_R
                    | gdk::Key::Alt_L
                    | gdk::Key::Alt_R
                    | gdk::Key::Meta_L
                    | gdk::Key::Meta_R
                    | gdk::Key::Super_L
                    | gdk::Key::Super_R
            ) {
                return glib::Propagation::Stop;
            }
            rec.replace(None);
            let key = if k == gdk::Key::BackSpace {
                String::new()
            } else {
                combination(k, c, state)
            };
            let id = KEYS[i].0;
            let conflict = KEYS.iter().find(|&&(other, _, _)| {
                other != id && !key.is_empty() && map.borrow()[other] == key
            });
            let map = map.clone();
            let group = group.clone();
            let change = move |ok: bool| {
                if ok && k != gdk::Key::Escape {
                    let mut b = map.borrow_mut();
                    if let Some(other) = conflict {
                        b.insert(other.0.into(), String::new());
                    }
                    b.insert(id.into(), key);
                }
                refresh(&group, &map.borrow());
            };
            if let Some(other) = conflict
                && k != gdk::Key::Escape
            {
                gtk::AlertDialog::builder()
                    .message(format!("Заменить сочетание «{}»?", other.1))
                    .buttons(["Нет", "Заменить"])
                    .build()
                    .choose(
                        win.upgrade().as_ref(),
                        None::<&gtk::gio::Cancellable>,
                        move |r| change(matches!(r, Ok(1))),
                    );
            } else {
                change(true);
            }
            glib::Propagation::Stop
        });
        dialog.add_controller(controller);
        let reset = gtk::Button::with_label("Сбросить клавиши");
        body.append(&reset);
        let map = bindings.clone();
        reset.connect_clicked(move |_| {
            recording.replace(None);
            map.replace(defaults());
            refresh(&buttons, &map.borrow());
        });
    }
    let done = gtk::Button::with_label(if help {
        "Закрыть"
    } else {
        "Применить"
    });
    done.add_css_class("suggested-action");
    body.append(&done);
    let win = dialog.downgrade();
    done.connect_clicked(move |_| {
        let Some(win) = win.upgrade() else { return };
        if !help {
            let next = Settings {
                mask: masks[mask.selected() as usize].into(),
                device: devices[device.selected() as usize].into(),
                bindings: bindings.borrow().clone(),
            };
            if let Err(e) = next.save() {
                gtk::AlertDialog::builder()
                    .message(e.to_string())
                    .build()
                    .show(Some(&win));
                return;
            }
            apply(next);
        }
        win.close();
    });
    dialog.present();
}
