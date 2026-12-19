use crate::{editor::Document, ui::Ui};
use gtk::{cairo::Context, gdk::ModifierType as M, glib, prelude::*};
use label_editor::{media::FrameTimes, model::color};
use std::rc::Rc;

const HEADER: f64 = 26.;
const LANE: f64 = 21.;

/// A frame occupies [PTS(i), PTS(i+1)). Every drawing and hit test uses this mapping.
struct Scale<'a> {
    times: &'a FrameTimes,
    start: f64,
    px: f64,
}
impl Scale<'_> {
    fn x(&self, frame: usize) -> f64 {
        (self.times.time(frame) - self.start) * self.px
    }
    fn frame(&self, x: f64) -> usize {
        self.times.frame_at(self.start + x / self.px)
    }
}
struct Span {
    id: u64,
    first: usize,
    last: usize,
    lane: usize,
}
#[derive(Default)]
pub struct Timeline {
    spans: Vec<Span>,
    lanes: usize,
    top: usize,
    start: f64,
    range: f64,
    drag: Option<f64>,
    cursor: f64,
}
impl Timeline {
    pub fn build(&mut self, d: &Document) {
        self.spans.clear();
        if !d.media.video {
            return;
        }
        for (&id, t) in &d.current.data.tracks {
            let mut keys = t.boxes.keys().copied();
            let Some(mut first) = keys.next() else {
                continue;
            };
            let mut last = first;
            for f in keys {
                if f > last + 1 {
                    self.spans.push(Span {
                        id,
                        first,
                        last,
                        lane: 0,
                    });
                    first = f;
                }
                last = f;
            }
            self.spans.push(Span {
                id,
                first,
                last,
                lane: 0,
            });
        }
        self.spans.sort_by_key(|s| s.first);
        let mut ends = vec![];
        for s in &mut self.spans {
            s.lane = ends
                .iter()
                .position(|&end| end < s.first)
                .unwrap_or(ends.len());
            if s.lane == ends.len() {
                ends.push(s.last);
            } else {
                ends[s.lane] = s.last;
            }
        }
        self.lanes = ends.len();
        self.top = self.top.min(self.lanes.saturating_sub(1));
    }
    fn visible(&self, times: &FrameTimes) -> f64 {
        if self.range == 0. {
            times.duration()
        } else {
            self.range.min(times.duration())
        }
    }
    fn scale<'a>(&self, times: &'a FrameTimes, width: f64) -> Scale<'a> {
        Scale {
            times,
            start: self.start,
            px: width.max(1.) / self.visible(times),
        }
    }
    pub fn follow(&mut self, frame: usize, times: &FrameTimes) {
        let start = times.time(frame);
        let span = self.visible(times);
        if start < self.start {
            self.start = start;
        } else if start >= self.start + span - 1e-9 {
            self.start = (times.time(frame + 1) - span).min(start).max(0.);
        }
    }
    fn zoom(&mut self, times: &FrameTimes, width: f64, delta: f64) {
        let old = self.visible(times);
        let min = times.duration() / times.frames as f64;
        self.range = (old * 1.25f64.powf(delta)).clamp(min, times.duration());
        self.start = (self.start + (old - self.range) * self.cursor / width.max(1.))
            .clamp(0., times.duration() - self.range);
    }
    fn snap(&self, scale: &Scale, x: f64) -> usize {
        self.spans
            .iter()
            .flat_map(|s| [s.first, s.last])
            .map(|f| (f, (scale.x(f) - x).abs()))
            .filter(|&(_, distance)| distance <= 6.)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or_else(|| scale.frame(x), |(f, _)| f)
    }
}
fn draw(ui: &Ui, ctx: &Context, w: f64, h: f64) -> Result<(), gtk::cairo::Error> {
    let doc = ui.doc.borrow();
    let Some(d) = doc.as_ref() else { return Ok(()) };
    let t = ui.timeline.borrow();
    let scale = t.scale(&d.times, w);
    let x = |frame| scale.x(frame);
    ctx.set_source_rgb(0.095, 0.115, 0.15);
    ctx.paint()?;
    ctx.set_font_size(11.);
    let first = scale.frame(0.);
    let last = scale.frame(w);
    if (last - first + 1) as f64 * 6. <= w {
        ctx.set_source_rgb(0.5, 0.57, 0.66);
        for frame in first..=last {
            ctx.rectangle(x(frame), HEADER - 5., 1., 5.);
        }
        ctx.fill()?;
    }
    let mut tick = first;
    while tick < d.media.frames && x(tick) < w {
        let x = x(tick);
        ctx.set_source_rgb(0.18, 0.21, 0.26);
        ctx.rectangle(x, 0., 1., h);
        ctx.fill()?;
        ctx.set_source_rgb(0.72, 0.78, 0.86);
        ctx.move_to(x + 4., 17.);
        let title = format!("{:.3} с  ·  #{}", d.times.time(tick), tick + 1);
        ctx.show_text(&title)?;
        let next = x + ctx.text_extents(&title)?.width() + 16.;
        tick = scale.frame(next).max(tick + 1);
        if scale.x(tick) < next {
            tick += 1;
        }
    }
    for s in &t.spans {
        if s.lane < t.top || x(s.last + 1) <= 0. || x(s.first) >= w {
            continue;
        }
        let y = HEADER + (s.lane - t.top) as f64 * LANE;
        if y > h {
            continue;
        }
        let left = x(s.first).max(0.);
        let width = x(s.last + 1).min(w) - left;
        let (r, g, b) = color(s.id);
        ctx.set_source_rgb(r, g, b);
        ctx.rectangle(left, y, width, LANE - 4.);
        ctx.fill_preserve()?;
        if Some(s.id) == d.current.selected {
            ctx.set_source_rgb(1., 1., 1.);
            ctx.set_line_width(2.);
            ctx.stroke()?;
        } else {
            ctx.new_path();
        }
        let label = &d.current.data.tracks[&s.id].label;
        for title in [format!("{} #{}", label, s.id), format!("#{}", s.id)] {
            let tw = ctx.text_extents(&title)?.width();
            if tw + 5. < width {
                ctx.set_source_rgb(0.04, 0.05, 0.06);
                ctx.move_to(left + (width - tw) * 0.5, y + 12.);
                ctx.show_text(&title)?;
                break;
            }
        }
    }
    let play = x(d.current.frame);
    ctx.set_source_rgb(1., 0.27, 0.35);
    ctx.rectangle(play - 1., 0., 2., h);
    ctx.fill()?;
    Ok(())
}
fn scrub(ui: &Rc<Ui>, x: f64, snap: bool) {
    let doc = ui.doc.borrow();
    let Some(d) = doc.as_ref() else { return };
    let t = ui.timeline.borrow();
    let scale = t.scale(&d.times, ui.ruler.width() as f64);
    let f = if snap {
        t.snap(&scale, x)
    } else {
        scale.frame(x)
    };
    drop(t);
    drop(doc);
    ui.seek(f);
}
pub fn connect(ui: &Rc<Ui>) {
    let weak = Rc::downgrade(ui);
    ui.ruler.set_draw_func(move |_, c, w, h| {
        if let Some(ui) = weak.upgrade() {
            let _ = draw(&ui, c, w as f64, h as f64);
        }
    });
    let click = gtk::GestureClick::new();
    let weak = Rc::downgrade(ui);
    click.connect_pressed(move |_, n, _, y| {
        if n == 2
            && y < HEADER
            && let Some(ui) = weak.upgrade()
        {
            let mut t = ui.timeline.borrow_mut();
            t.start = 0.;
            t.range = 0.;
            drop(t);
            ui.refresh(false);
        }
    });
    ui.ruler.add_controller(click);
    let drag = gtk::GestureDrag::new();
    let weak = Rc::downgrade(ui);
    drag.connect_drag_begin(move |_, x, y| {
        if let Some(ui) = weak.upgrade() {
            ui.pause();
            ui.canvas.grab_focus();
            let mut t = ui.timeline.borrow_mut();
            t.drag = (y < HEADER).then_some(x);
            if y < HEADER {
                drop(t);
                scrub(&ui, x, false);
            } else {
                let lane = t.top + ((y - HEADER) / LANE) as usize;
                let doc = ui.doc.borrow();
                let Some(d) = doc.as_ref() else { return };
                let at = t.scale(&d.times, ui.ruler.width() as f64).frame(x);
                drop(doc);
                let id = t
                    .spans
                    .iter()
                    .find(|s| {
                        s.lane == lane
                            && (y - HEADER) % LANE < LANE - 4.
                            && (s.first..=s.last).contains(&at)
                    })
                    .map(|s| s.id);
                drop(t);
                ui.seek(at);
                ui.select(id);
            }
        }
    });
    let weak = Rc::downgrade(ui);
    drag.connect_drag_update(move |g, dx, _| {
        if let Some(ui) = weak.upgrade() {
            let start = ui.timeline.borrow().drag;
            if let Some(x) = start {
                scrub(
                    &ui,
                    x + dx,
                    !g.current_event_state().contains(M::CONTROL_MASK),
                );
            }
        }
    });
    ui.ruler.add_controller(drag);
    let motion = gtk::EventControllerMotion::new();
    let weak = Rc::downgrade(ui);
    motion.connect_motion(move |_, x, _| {
        if let Some(ui) = weak.upgrade() {
            ui.timeline.borrow_mut().cursor = x;
        }
    });
    ui.ruler.add_controller(motion);
    let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::BOTH_AXES);
    let weak = Rc::downgrade(ui);
    scroll.connect_scroll(move |g, dx, dy| {
        if let Some(ui) = weak.upgrade() {
            let state = g.current_event_state();
            let (times, frame) = {
                let doc = ui.doc.borrow();
                let Some(d) = doc.as_ref() else {
                    return glib::Propagation::Proceed;
                };
                (d.times.clone(), d.target())
            };
            let mut t = ui.timeline.borrow_mut();
            let w = ui.ruler.width() as f64;
            let delta = if dy == 0. { dx } else { dy };
            if state.contains(M::ALT_MASK) {
                t.zoom(&times, w, delta);
            } else if state.contains(M::SHIFT_MASK) {
                t.top = t
                    .top
                    .saturating_add_signed(delta.signum() as isize)
                    .min(t.lanes.saturating_sub(1));
            } else if dx.abs() > dy.abs() {
                let px = t.scale(&times, w).px;
                t.start = (t.start + dx * 40. / px).clamp(0., times.duration() - t.visible(&times));
            } else {
                let pos = frame.saturating_add_signed(dy.signum() as isize);
                drop(t);
                ui.pause();
                ui.seek(pos);
            }
            ui.ruler.queue_draw();
        }
        glib::Propagation::Stop
    });
    ui.ruler.add_controller(scroll);
}

#[cfg(test)]
mod tests {
    use super::*;
    use label_editor::model::Media;

    #[test]
    fn frame_edges_survive_zoom_and_resize() {
        let times = FrameTimes::nominal(&Media {
            path: "test.mp4".into(),
            video: true,
            frames: 1001,
            fps: 30000. / 1001.,
            width: 640,
            height: 360,
            images: vec![],
        });
        let mut t = Timeline {
            cursor: 451.5,
            ..Default::default()
        };
        let at = t.scale(&times, 1024.).frame(t.cursor);
        t.zoom(&times, 1024., -12.);
        assert_eq!(t.scale(&times, 1024.).frame(t.cursor), at);
        for w in [421., 1024., 1667.] {
            let scale = t.scale(&times, w);
            for f in scale.frame(0.)..=scale.frame(w) {
                assert_eq!(scale.frame(scale.x(f)), f);
                assert_eq!(scale.frame(scale.x(f + 1) - 0.01), f);
            }
        }
        t.follow(1000, &times);
        assert_eq!(t.scale(&times, 1024.).frame(1024.), 1000);
        t.follow(0, &times);
        assert_eq!(t.scale(&times, 1024.).x(0), 0.);
    }
}
