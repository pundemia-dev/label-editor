use crate::ui::{Ui, col, confirm, error, field, row, spin, text};
use anyhow::{Context, Result, ensure};
use gtk::{glib, prelude::*};
use label_editor::{batch::Batch, inference::Engine, media::Decoder, model::*};
use std::{
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

enum Outcome {
    Region(Rect, Vec<Detection>, Target, bool),
    Masks(Vec<(u64, usize, Rect)>),
    Batch(Annotations, PathBuf, bool),
}
struct Work {
    cancel: Arc<AtomicBool>,
    progress: mpsc::Sender<(usize, usize)>,
}
impl Work {
    fn report(&self, i: usize, n: usize) -> Result<()> {
        ensure!(!self.cancel.load(Ordering::Relaxed), "Остановлено");
        self.progress.send((i, n))?;
        Ok(())
    }
}
impl Ui {
    fn options(&self) -> Batch {
        let mut b = Batch::default();
        let o = &mut b.detector;
        o.model = self.model.text().trim().into();
        o.classes = self.detector_classes.text().trim().to_owned();
        o.conf = self.conf.value();
        o.imgsz = self.imgsz.value_as_int() as u32;
        o.device = self.settings.borrow().device.clone();
        b
    }
    fn start_job(
        self: &Rc<Self>,
        msg: &str,
        job: impl FnOnce(Work) -> Result<Outcome> + Send + 'static,
    ) {
        self.pause();
        self.view.borrow_mut().cancel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel.replace(Some(cancel.clone()));
        self.status.set_text(msg);
        self.progress.set_fraction(0.);
        self.refresh(false);
        let (progress, rx) = mpsc::channel();
        let start = Instant::now();
        let task = std::thread::spawn(move || job(Work { cancel, progress }));
        let mut task = Some(task);
        let ui = self.clone();
        let msg = msg.to_owned();
        glib::timeout_add_local(Duration::from_millis(80), move || {
            if let Some((i, n)) = rx.try_iter().last() {
                let ratio = i as f64 / n.max(1) as f64;
                ui.progress.set_fraction(ratio);
                if i > 0 {
                    let eta = start.elapsed().as_secs_f64() * (1. - ratio) / ratio;
                    ui.status.set_text(&format!(
                        "{msg}  ·  {:.0}%  ·  осталось {:.0} с",
                        ratio * 100.,
                        eta
                    ));
                }
            }
            if !task.as_ref().unwrap().is_finished() {
                return glib::ControlFlow::Continue;
            }
            let result = task
                .take()
                .unwrap()
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("Ошибка фоновой операции")));
            let cancelled = ui.cancel.take().unwrap().load(Ordering::Relaxed);
            ui.status.set_text(if cancelled {
                "Остановлено"
            } else {
                "Готово"
            });
            match result {
                Ok(Outcome::Region(roi, found, target, replace)) if !cancelled => {
                    ui.status.set_text(&format!("Найдено: {}", found.len()));
                    ui.edit(|a, f, s| a.detect(f, roi, found, target, replace, *s));
                }
                Ok(Outcome::Masks(changes)) => {
                    ui.status.set_text(&format!(
                        "{}Уточнено боксов: {}",
                        if cancelled {
                            "Остановлено. "
                        } else {
                            ""
                        },
                        changes.len()
                    ));
                    ui.edit(|a, _, _| {
                        for (id, f, rect) in changes {
                            if let Some(b) = a.tracks.get_mut(&id).and_then(|t| t.boxes.get_mut(&f))
                            {
                                b.rect = rect;
                                b.interpolated = false;
                            }
                        }
                    });
                }
                Ok(Outcome::Batch(data, out, load)) => {
                    ui.status.set_text(&format!("Сохранено: {}", out.display()));
                    if load && !cancelled {
                        ui.new_class.set_selected(gtk::INVALID_LIST_POSITION);
                        ui.doc.borrow_mut().as_mut().unwrap().replace(data, out);
                    }
                }
                Err(e) if !cancelled => {
                    ui.status.set_text("Ошибка обработки");
                    error(&ui.window, format!("{e:#}"));
                }
                _ => {}
            }
            ui.refresh(true);
            glib::ControlFlow::Break
        });
    }
    pub fn detect(self: &Rc<Self>, roi: Rect, target: Target) {
        let (m, f) = {
            let doc = self.doc.borrow();
            let d = doc.as_ref().unwrap();
            (d.media.clone(), d.current.frame)
        };
        let opts = self.options().detector;
        let replace = self.replace.is_active();
        self.start_job("Распознавание YOLO…", move |_| {
            let img = Decoder::new(&m).frame(f)?;
            let mut engine = Engine::detector(&opts)?;
            Ok(Outcome::Region(
                roi,
                engine.region(img, &opts, roi)?,
                target,
                replace,
            ))
        });
    }
    pub fn refine(self: &Rc<Self>) {
        let doc = self.doc.borrow();
        let d = doc.as_ref().unwrap();
        let m = d.media.clone();
        let mut tasks = std::collections::BTreeMap::new();
        if m.video && self.all.is_active() {
            for (&id, t) in &d.current.data.tracks {
                for (&f, a) in &t.boxes {
                    tasks.entry(f).or_insert_with(Vec::new).push((id, a.rect));
                }
            }
        } else if let (Some(id), Some(a)) = (d.current.selected, d.selected_box()) {
            tasks.insert(d.current.frame, vec![(id, a.rect)]);
        }
        if tasks.is_empty() {
            self.status.set_text("Выберите бокс на текущем кадре");
            return;
        }
        drop(doc);
        let settings = self.settings.borrow().clone();
        self.start_job("Уточнение SAM…", move |work| {
            let total = tasks.len();
            let tasks = std::sync::Mutex::new(tasks.into_iter());
            let done = std::sync::atomic::AtomicUsize::new(0);
            let worker = |device: &str| -> Result<Vec<(u64, usize, Rect)>> {
                let mut decoder = Decoder::new(&m);
                let mut engine = Engine::mask(&settings.mask, device)?;
                let mut changes = vec![];
                loop {
                    let Some((frame, boxes)) = tasks.lock().unwrap().next() else {
                        break;
                    };
                    if work.cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let img = decoder.frame(frame)?;
                    for (id, rect) in boxes {
                        if work.cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Some(r) = engine.refine(&img, rect)?
                            && r != rect
                        {
                            changes.push((id, frame, r));
                        }
                    }
                    let _ = work.report(done.fetch_add(1, Ordering::Relaxed) + 1, total);
                }
                Ok(changes)
            };
            let changes = if settings.device == "GPU + CPU" && total > 1 {
                std::thread::scope(|scope| -> Result<_> {
                    let cpu = scope.spawn(|| worker("CPU"));
                    let mut changes = worker("GPU")?;
                    changes.extend(cpu.join().ok().context("Ошибка CPU")??);
                    Ok(changes)
                })?
            } else {
                worker(&settings.device)?
            };
            Ok(Outcome::Masks(changes))
        });
    }
    pub fn batch_dialog(self: &Rc<Self>) {
        let doc = self.doc.borrow();
        let d = doc.as_ref().unwrap();
        let m = d.media.clone();
        let dirty = d.dirty();
        drop(doc);
        let opts = self.options();
        let dialog = gtk::Window::builder()
            .transient_for(&self.window)
            .modal(true)
            .title("Разметить всё видео")
            .default_width(550)
            .build();
        let body = col();
        body.add_css_class("panel");
        dialog.set_child(Some(&body));
        let model = field(&opts.detector.model, 40);
        let classes = field(&opts.detector.classes, 24);
        let conf = spin(0., 1., 0.01, opts.detector.conf);
        let size = spin(32., 16384., 32., opts.detector.imgsz as f64);
        let stride = spin(1., 500., 1., 1.);
        let batch = spin(1., 256., 1., 4.);
        let suggested = |model: &str, step: i32| {
            let stem = std::path::Path::new(model)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy();
            m.path
                .with_file_name(format!("{}_autolabel_{stem}_stride{step}", m.name()))
                .display()
                .to_string()
        };
        let out = field(&suggested(&opts.detector.model, 1), 44);
        for (name, widget) in [
            ("Модель", model.upcast_ref::<gtk::Widget>()),
            ("Классы", classes.upcast_ref()),
            ("Порог", conf.upcast_ref()),
            ("Размер", size.upcast_ref()),
            ("Шаг кадров", stride.upcast_ref()),
            ("Батч", batch.upcast_ref()),
            ("Папка", out.upcast_ref()),
        ] {
            let line = row();
            let l = text(name);
            l.set_width_chars(12);
            line.append(&l);
            line.append(widget);
            body.append(&line);
        }
        let folder = out.clone();
        let mdl = model.clone();
        let media = m.clone();
        stride.connect_value_changed(move |s| {
            let path = PathBuf::from(mdl.text().as_str());
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            let prefix = media
                .path
                .with_file_name(format!("{}_autolabel_{stem}_stride", media.name()))
                .display()
                .to_string();
            if folder.text().starts_with(&prefix) {
                folder.set_text(&format!("{prefix}{}", s.value_as_int()));
            }
        });
        let filter = gtk::CheckButton::with_label("Фильтр фона");
        let load = gtk::CheckButton::with_label("Загрузить результат в редактор");
        load.set_active(true);
        body.append(&filter);
        body.append(&load);
        let go = gtk::Button::with_label("Запустить");
        go.add_css_class("suggested-action");
        body.append(&go);
        let ui = self.clone();
        let win = dialog.downgrade();
        go.connect_clicked(move |_| {
            let mut opts = opts.clone();
            opts.detector.model = model.text().trim().into();
            opts.detector.classes = classes.text().trim().into();
            opts.detector.imgsz = size.value_as_int() as u32;
            opts.detector.conf = conf.value();
            opts.tracking.stride = stride.value_as_int() as usize;
            opts.tracking.batch_size = batch.value_as_int() as usize;
            opts.tracking.background_filter = filter.is_active();
            let out = PathBuf::from(out.text().trim());
            let load = load.is_active();
            let m = m.clone();
            let ui = ui.clone();
            let parent = ui.window.clone();
            if let Some(win) = win.upgrade() {
                win.close();
            }
            let run = move || {
                ui.start_job("Авторазметка…", move |work| {
                    let data = opts.run(&m, &out, |i, n| work.report(i, n))?;
                    Ok(Outcome::Batch(data, out, load))
                })
            };
            if load && dirty {
                confirm(
                    &parent,
                    "Загрузка результата заменит несохранённые изменения. Продолжить?",
                    run,
                );
            } else {
                run();
            }
        });
        dialog.present();
    }
}
