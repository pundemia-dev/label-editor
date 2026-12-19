use crate::{editor::Document, ui::Ui};
use gtk::{cairo::Context, glib, prelude::*};
use label_editor::model::*;
use std::rc::Rc;

type Point = (f64, f64);
#[derive(Clone, Copy)]
enum Drag {
    Pan(Point),
    Draw(Point),
    Edit {
        start: Point,
        original: Rect,
        handle: (i8, i8),
    },
}
#[derive(Default)]
pub struct View {
    zoom: Option<f64>,
    offset: Point,
    drag: Option<Drag>,
    preview: Option<Rect>,
}
impl View {
    pub fn cancel(&mut self) -> bool {
        self.preview = None;
        self.drag.take().is_some()
    }
    fn transform(&self, area: &gtk::DrawingArea, d: &Document) -> (f64, f64, f64) {
        let (w, h) = d.size();
        let (aw, ah) = (area.width() as f64, area.height() as f64);
        let z = self
            .zoom
            .unwrap_or_else(|| (aw / w as f64).min(ah / h as f64))
            .max(0.001);
        (
            z,
            (aw - w as f64 * z) * 0.5 + self.offset.0,
            (ah - h as f64 * z) * 0.5 + self.offset.1,
        )
    }
}
fn handles(r: Rect) -> impl Iterator<Item = (i8, i8, f64, f64)> {
    let (cx, cy) = r.center();
    (-1..=1).flat_map(move |i| {
        (-1..=1).filter_map(move |j| {
            ((i, j) != (0, 0)).then_some((
                i,
                j,
                [r.x1, cx, r.x2][(i + 1) as usize],
                [r.y1, cy, r.y2][(j + 1) as usize],
            ))
        })
    })
}
fn draw(ui: &Ui, ctx: &Context) -> Result<(), gtk::cairo::Error> {
    ctx.set_source_rgb(0.035, 0.043, 0.06);
    ctx.paint()?;
    let doc = ui.doc.borrow();
    let Some(d) = doc.as_ref() else {
        let (x, y) = (
            ui.canvas.width() as f64 / 2.,
            ui.canvas.height() as f64 / 2.,
        );
        for (msg, size, dy) in [
            ("Label Editor", 26., -14.),
            ("Откройте файл или папку с изображениями", 14., 18.),
            ("Ctrl+O   ·   Ctrl+Shift+O", 13., 48.),
        ] {
            ctx.set_source_rgb(0.67, 0.76, 0.89);
            ctx.set_font_size(size);
            ctx.move_to(x - ctx.text_extents(msg)?.width() / 2., y + dy);
            ctx.show_text(msg)?;
        }
        return Ok(());
    };
    let view = ui.view.borrow();
    let (z, x, y) = view.transform(&ui.canvas, d);
    let Some((frame, img)) = &d.pixbuf else {
        return Ok(());
    };
    ctx.save()?;
    ctx.translate(x, y);
    ctx.scale(z, z);
    ctx.set_source_pixbuf(img, 0., 0.);
    ctx.paint()?;
    ctx.restore()?;
    let screen = |r: Rect| Rect {
        x1: r.x1 * z + x,
        x2: r.x2 * z + x,
        y1: r.y1 * z + y,
        y2: r.y2 * z + y,
    };
    ctx.set_font_size(12.);
    for selected in [false, true] {
        for (id, name, a) in d.current.data.at(*frame) {
            if (d.current.selected == Some(id)) != selected {
                continue;
            }
            let r = screen(
                if selected && matches!(view.drag, Some(Drag::Edit { .. })) {
                    view.preview.unwrap_or(a.rect)
                } else {
                    a.rect
                },
            );
            let (red, green, blue) = color(id);
            ctx.set_source_rgb(red, green, blue);
            ctx.set_line_width(if selected { 2.6 } else { 1.6 });
            ctx.rectangle(r.x1, r.y1, r.width(), r.height());
            ctx.stroke()?;
            let title = format!("{name} #{id}");
            let label_y = (r.y1 - 19.).max(0.);
            let width = ctx.text_extents(&title)?.width() + 10.;
            ctx.rectangle(r.x1, label_y, width, 18.);
            ctx.fill()?;
            ctx.set_source_rgb(0.03, 0.04, 0.06);
            ctx.move_to(r.x1 + 4., label_y + 13.);
            ctx.show_text(&title)?;
            if selected {
                for (_, _, x, y) in handles(r) {
                    ctx.rectangle(x - 3.5, y - 3.5, 7., 7.);
                    ctx.set_source_rgb(1., 1., 1.);
                    ctx.fill_preserve()?;
                    ctx.set_source_rgb(0., 0., 0.);
                    ctx.set_line_width(1.);
                    ctx.stroke()?;
                }
            }
        }
    }
    if matches!(view.drag, Some(Drag::Draw(_)))
        && let Some(r) = view.preview
    {
        let r = screen(r);
        ctx.rectangle(r.x1, r.y1, r.width(), r.height());
        ctx.set_source_rgba(0.2, 0.7, 1., 0.18);
        ctx.fill_preserve()?;
        ctx.set_source_rgb(0.4, 0.9, 1.);
        ctx.set_line_width(1.5);
        ctx.set_dash(&[6., 4.], 0.);
        ctx.stroke()?;
    }
    ctx.set_source_rgba(0., 0., 0., 0.7);
    ctx.rectangle(6., 6., 78., 22.);
    ctx.fill()?;
    ctx.set_source_rgb(0.9, 0.93, 1.);
    ctx.move_to(13., 21.);
    ctx.show_text(&format!("{:.1} %", z * 100.))?;
    Ok(())
}

fn crosshair(ui: &Ui, ctx: &Context) -> Result<(), gtk::cairo::Error> {
    let Some((px, py)) = ui.pointer.get() else {
        return Ok(());
    };
    let doc = ui.doc.borrow();
    let Some(d) = doc.as_ref().filter(|d| d.media.video && d.pixbuf.is_some()) else {
        return Ok(());
    };
    let (z, x, y) = ui.view.borrow().transform(&ui.canvas, d);
    let (w, h) = d.size();
    let left = x.max(0.);
    let top = y.max(0.);
    let right = (x + w as f64 * z).min(ui.canvas.width() as f64);
    let bottom = (y + h as f64 * z).min(ui.canvas.height() as f64);
    if !(left..right).contains(&px) || !(top..bottom).contains(&py) {
        return Ok(());
    }
    ctx.rectangle(left, top, right - left, bottom - top);
    ctx.clip();
    let (px, py) = (px.floor() + 0.5, py.floor() + 0.5);
    ctx.move_to(left, py);
    ctx.line_to(right, py);
    ctx.move_to(px, top);
    ctx.line_to(px, bottom);
    ctx.set_source_rgba(0., 0., 0., 0.45);
    ctx.set_line_width(3.);
    ctx.stroke_preserve()?;
    ctx.set_source_rgba(1., 1., 1., 0.85);
    ctx.set_line_width(1.);
    ctx.stroke()
}

fn begin(ui: &Rc<Ui>, button: u32, x: f64, y: f64) {
    if ui.busy() {
        return;
    }
    ui.canvas.grab_focus();
    ui.pause();
    let doc = ui.doc.borrow();
    let Some(d) = doc.as_ref() else { return };
    if d.pixbuf.is_none() || d.pending.is_some() {
        return;
    }
    let mut v = ui.view.borrow_mut();
    v.cancel();
    let (z, ox, oy) = v.transform(&ui.canvas, d);
    let start = ((x - ox) / z, (y - oy) / z);
    if button != 1 {
        v.drag = Some(Drag::Pan(v.offset));
        return;
    }
    if ui.tool.get() != "tool.select" {
        if ui.tool.get() == "tool.into_track" && d.current.selected.is_none() {
            ui.status.set_text("Сначала выберите трек");
            return;
        }
        v.drag = Some(Drag::Draw(start));
        return;
    }
    if let Some(a) = d.selected_box()
        && let Some((i, j, _, _)) = handles(a.rect).find(|&(_, _, hx, hy)| {
            (hx - start.0).abs() * z <= 6. && (hy - start.1).abs() * z <= 6.
        })
    {
        v.drag = Some(Drag::Edit {
            start,
            original: a.rect,
            handle: (i, j),
        });
        return;
    }
    let hit = d
        .current
        .data
        .at(d.current.frame)
        .filter(|(_, _, a)| a.rect.contains(start))
        .min_by(|(_, _, a), (_, _, b)| {
            (a.rect.width() * a.rect.height()).total_cmp(&(b.rect.width() * b.rect.height()))
        })
        .map(|(id, _, a)| (id, a.rect));
    if let Some((_, original)) = hit {
        v.drag = Some(Drag::Edit {
            start,
            original,
            handle: (0, 0),
        });
    }
    drop(v);
    drop(doc);
    ui.select(hit.map(|h| h.0));
}
fn update(ui: &Ui, dx: f64, dy: f64) {
    let doc = ui.doc.borrow();
    let Some(d) = doc.as_ref() else { return };
    let mut v = ui.view.borrow_mut();
    let (z, _, _) = v.transform(&ui.canvas, d);
    let (w, h) = d.size();
    let (a, b) = (dx / z, dy / z);
    match v.drag {
        None => return,
        Some(Drag::Pan(p)) => {
            v.offset = (p.0 + dx, p.1 + dy);
            ui.crosshair.queue_draw();
        }
        Some(Drag::Draw(p)) => v.preview = Some(Rect::between(p, (p.0 + a, p.1 + b))),
        Some(Drag::Edit {
            original: r,
            handle: (i, j),
            start,
        }) => {
            let rect = if (i, j) == (0, 0) {
                let a = a.clamp(-r.x1, w as f64 - r.x2);
                let b = b.clamp(-r.y1, h as f64 - r.y2);
                Rect {
                    x1: r.x1 + a,
                    x2: r.x2 + a,
                    y1: r.y1 + b,
                    y2: r.y2 + b,
                }
            } else {
                let x = start.0 + a;
                let y = start.1 + b;
                Rect::between(
                    (if i < 0 { x } else { r.x1 }, if j < 0 { y } else { r.y1 }),
                    (if i > 0 { x } else { r.x2 }, if j > 0 { y } else { r.y2 }),
                )
            };
            v.preview = Some(rect.clipped(w, h));
        }
    }
    ui.canvas.queue_draw();
}
fn finish(ui: &Rc<Ui>) {
    let (drag, r) = {
        let mut v = ui.view.borrow_mut();
        (v.drag.take(), v.preview.take())
    };
    ui.canvas.queue_draw();
    let (Some(drag), Some(r)) = (drag, r) else {
        return;
    };
    let (w, h) = ui.doc.borrow().as_ref().unwrap().size();
    let r = r.clipped(w, h);
    if matches!(drag, Drag::Edit { .. }) {
        ui.edit(|a, f, s| {
            if let Some(b) = s
                .and_then(|id| a.tracks.get_mut(&id))
                .and_then(|t| t.boxes.get_mut(&f))
                && b.rect != r
            {
                b.rect = r;
                b.interpolated = false;
            }
        });
        return;
    }
    if r.width() < 2. || r.height() < 2. {
        return;
    }
    match ui.tool.get() {
        "tool.new" => {
            let Some(label) = crate::ui::selected_class(&ui.new_class) else {
                ui.status
                    .set_text("Создайте класс кнопкой «+ Класс…» справа");
                return;
            };
            ui.edit(|a, f, s| {
                let id = a.next_id();
                a.put(id, f, &label, Annotation::manual(r));
                *s = Some(id);
            });
        }
        "tool.into_track" => ui.edit(|a, f, s| {
            if let Some(t) = s.and_then(|id| a.tracks.get_mut(&id)) {
                t.boxes.insert(f, Annotation::manual(r));
            }
        }),
        tool => {
            ui.tool.set("tool.select");
            ui.detect(
                r,
                if tool == "tool.region_into_track" {
                    Target::Into
                } else {
                    Target::New
                },
            );
        }
    }
}
pub fn connect(ui: &Rc<Ui>) {
    let weak = Rc::downgrade(ui);
    ui.crosshair.set_draw_func(move |_, ctx, _, _| {
        if let Some(ui) = weak.upgrade() {
            let _ = crosshair(&ui, ctx);
        }
    });
    let weak = Rc::downgrade(ui);
    ui.canvas.set_draw_func(move |_, ctx, _, _| {
        if let Some(ui) = weak.upgrade() {
            let _ = draw(&ui, ctx);
        }
    });
    let drag = gtk::GestureDrag::new();
    drag.set_button(0);
    let weak = Rc::downgrade(ui);
    drag.connect_drag_begin(move |g, x, y| {
        if let Some(ui) = weak.upgrade() {
            begin(&ui, g.current_button(), x, y);
        }
    });
    let weak = Rc::downgrade(ui);
    drag.connect_drag_update(move |_, x, y| {
        if let Some(ui) = weak.upgrade() {
            update(&ui, x, y);
        }
    });
    let weak = Rc::downgrade(ui);
    drag.connect_drag_end(move |_, x, y| {
        if let Some(ui) = weak.upgrade() {
            if x != 0. || y != 0. {
                update(&ui, x, y);
            }
            finish(&ui);
        }
    });
    ui.canvas.add_controller(drag);
    let motion = gtk::EventControllerMotion::new();
    let weak = Rc::downgrade(ui);
    motion.connect_motion(move |_, x, y| {
        if let Some(ui) = weak.upgrade() {
            ui.pointer.set(Some((x, y)));
            ui.crosshair.queue_draw();
        }
    });
    let weak = Rc::downgrade(ui);
    motion.connect_leave(move |_| {
        if let Some(ui) = weak.upgrade() {
            ui.pointer.set(None);
            ui.crosshair.queue_draw();
        }
    });
    ui.canvas.add_controller(motion);
    let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
    let weak = Rc::downgrade(ui);
    scroll.connect_scroll(move |_, _, dy| {
        if let Some(ui) = weak.upgrade()
            && let Some(d) = ui.doc.borrow().as_ref()
        {
            let mut v = ui.view.borrow_mut();
            let (z, x, y) = v.transform(&ui.canvas, d);
            let zoom = (z * 1.14f64.powf(-dy)).clamp(0.001, 80.);
            let (px, py) = ui.pointer.get().unwrap_or((
                ui.canvas.width() as f64 / 2.,
                ui.canvas.height() as f64 / 2.,
            ));
            let factor = 1. - zoom / z;
            let (w, h) = d.size();
            v.offset.0 += (px - x - w as f64 * z * 0.5) * factor;
            v.offset.1 += (py - y - h as f64 * z * 0.5) * factor;
            v.zoom = Some(zoom);
            ui.canvas.queue_draw();
            ui.crosshair.queue_draw();
        }
        glib::Propagation::Stop
    });
    ui.canvas.add_controller(scroll);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Args;
    use std::{
        process::Command,
        time::{Duration, Instant},
    };

    fn wait(ui: &Ui) {
        let start = Instant::now();
        let ctx = glib::MainContext::default();
        while start.elapsed() < Duration::from_secs(8) {
            ctx.iteration(true);
            if ui
                .doc
                .borrow()
                .as_ref()
                .is_some_and(|d| d.pixbuf.is_some() && d.pending.is_none())
                && start.elapsed() > Duration::from_millis(150)
            {
                return;
            }
        }
        panic!("Кадр не появился: {}", ui.status.text());
    }
    fn create_class(ui: &Rc<Ui>, label: &str) {
        ui.action("class.create");
        let win = gtk::Window::list_toplevels()
            .into_iter()
            .filter_map(|w| w.downcast::<gtk::Window>().ok())
            .find(|w| w.title().as_deref() == Some("Новый класс"))
            .unwrap();
        let entry = win
            .child()
            .unwrap()
            .first_child()
            .unwrap()
            .next_sibling()
            .unwrap()
            .downcast::<gtk::Entry>()
            .unwrap();
        let create = win
            .default_widget()
            .unwrap()
            .downcast::<gtk::Button>()
            .unwrap();
        entry.set_text("  ");
        create.emit_clicked();
        assert!(win.is_visible());
        entry.set_text(label);
        create.emit_clicked();
        assert_eq!(
            crate::ui::selected_class(&ui.new_class).as_deref(),
            Some(label)
        );
    }
    #[test]
    #[ignore = "Требуется дисплей GTK и FFmpeg"]
    fn gtk_workflow() -> anyhow::Result<()> {
        gtk::init()?;
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("sample.mp4");
        assert!(
            Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=640x360:rate=10:duration=2",
                    "-c:v",
                    "mpeg4"
                ])
                .arg(&path)
                .status()?
                .success()
        );
        let app = gtk::Application::builder()
            .application_id("io.github.label_editor.Test")
            .flags(gtk::gio::ApplicationFlags::NON_UNIQUE)
            .build();
        app.register(None::<&gtk::gio::Cancellable>)?;
        let ui = Ui::start(
            &app,
            &Args {
                input: Some(path),
                labels: None,
                frame: 2,
            },
        );
        wait(&ui);
        assert!(ui.buttons.values().all(|b| b.has_tooltip()));
        create_class(&ui, "чайка");
        create_class(&ui, "ворона");
        ui.action("app.undo");
        assert_eq!(ui.new_class.model().unwrap().n_items(), 1);
        ui.action("app.redo");
        ui.new_class.set_selected(1);
        let pane = ui
            .canvas
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .downcast::<gtk::Paned>()
            .unwrap();
        let old_width = ui.canvas.width();
        let left = pane.parent().unwrap().downcast::<gtk::Paned>().unwrap();
        let vertical = ui.ruler.parent().unwrap().downcast::<gtk::Paned>().unwrap();
        let old_height = ui.ruler.height();
        assert!(left.position() >= 220);
        left.set_position(left.position() + 10);
        pane.set_position(pane.position() - 40);
        vertical.set_position(vertical.position() - 20);
        wait(&ui);
        assert!(ui.canvas.width() < old_width);
        assert!(ui.ruler.height() > old_height);
        let (x, y) = (
            ui.canvas.width() as f64 / 2.,
            ui.canvas.height() as f64 / 2.,
        );
        ui.action("tool.new");
        begin(&ui, 1, x, y);
        update(&ui, 90., 65.);
        finish(&ui);
        assert_eq!(ui.tool.get(), "tool.new");
        assert_eq!(
            ui.doc
                .borrow()
                .as_ref()
                .unwrap()
                .selected()
                .unwrap()
                .1
                .label,
            "ворона"
        );
        ui.action("selection.clear");
        ui.action("track.prolong_next");
        {
            let doc = ui.doc.borrow();
            let d = doc.as_ref().unwrap();
            assert_eq!(d.pending, Some(3));
            assert_eq!(d.current.frame, 2);
            assert_eq!(d.pixbuf.as_ref().unwrap().0, 2);
        }
        wait(&ui);
        assert_eq!(ui.doc.borrow().as_ref().unwrap().current.frame, 3);
        ui.action("app.undo");
        wait(&ui);
        ui.action("app.redo");
        wait(&ui);
        begin(&ui, 1, x + 20., y + 20.);
        update(&ui, 32., 4.);
        finish(&ui);
        create_class(&ui, "грач");
        ui.action("apply");
        ui.action("app.save");
        {
            let doc = ui.doc.borrow();
            let d = doc.as_ref().unwrap();
            let data = label_editor::formats::load(&d.out.join("tracks.json"), &d.media)?;
            assert_eq!(data.classes, ["чайка", "ворона", "грач"]);
            assert_eq!(data.tracks[&0].label, "грач");
            assert_eq!(data.tracks[&0].boxes.len(), 2);
            assert!(data.tracks[&0].boxes[&3].rect.x1 > data.tracks[&0].boxes[&2].rect.x1);
            assert!(!d.dirty());
        }
        ui.pointer.set(Some((x + 170., y - 70.)));
        ui.crosshair.queue_draw();
        if let Some(path) = std::env::var_os("LABEL_EDITOR_TEST_SNAPSHOT") {
            wait(&ui);
            let paint = gtk::WidgetPaintable::new(Some(&ui.window));
            let snap = gtk::Snapshot::new();
            paint.snapshot(&snap, ui.window.width() as f64, ui.window.height() as f64);
            let node = snap.to_node().unwrap();
            let renderer = ui.window.renderer().unwrap();
            renderer.render_texture(&node, None).save_to_png(path)?;
        }
        for zoom in [0.65, 1.75] {
            ui.view.borrow_mut().zoom = Some(zoom);
            let from = ui.doc.borrow().as_ref().unwrap().current.frame;
            ui.action("transport.play_pause");
            let start = Instant::now();
            loop {
                glib::MainContext::default().iteration(true);
                let doc = ui.doc.borrow();
                let d = doc.as_ref().unwrap();
                assert_eq!(d.pixbuf.as_ref().unwrap().0, d.current.frame);
                if d.current.frame >= from + 3 {
                    break;
                }
                assert!(start.elapsed() < Duration::from_secs(5));
            }
            ui.pause();
        }
        ui.window.close();
        Ok(())
    }
}
