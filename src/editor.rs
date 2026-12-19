use anyhow::Result;
use gtk::{
    gdk_pixbuf::{Colorspace, Pixbuf},
    glib,
};
use label_editor::{
    formats,
    media::{self, Decoder, FrameTimes},
    model::*,
};
use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::mpsc::{self, Receiver, Sender},
};

#[derive(Clone)]
pub struct Snapshot {
    pub data: Rc<Annotations>,
    pub frame: usize,
    pub selected: Option<u64>,
}
pub struct Document {
    pub media: Media,
    pub out: PathBuf,
    pub current: Snapshot,
    saved: Rc<Annotations>,
    pub undo: Vec<Snapshot>,
    pub redo: Vec<Snapshot>,
    pub pixbuf: Option<(usize, Pixbuf)>,
    pub times: FrameTimes,
    pub pending: Option<usize>,
    requests: Sender<usize>,
    results: Receiver<(usize, FrameTimes, Result<image::RgbImage>)>,
}
impl Document {
    pub fn open(path: &Path, labels: Option<PathBuf>, frame: usize) -> Result<Self> {
        let media = media::open(path)?;
        let frame = frame.min(media.frames - 1);
        let (data, out) = if let Some(file) = labels.or_else(|| formats::discover(&media)) {
            (formats::load(&file, &media)?, formats::root(&file))
        } else {
            (Annotations::default(), media.output())
        };
        let (requests, rx) = mpsc::channel();
        let (tx, results) = mpsc::sync_channel(2);
        let mut decoder = Decoder::new(&media);
        std::thread::spawn(move || {
            let times = decoder.frame_times();
            while let Ok(mut i) = rx.recv() {
                // During a scrub, decode only the most recent request.
                while let Ok(next) = rx.try_recv() {
                    i = next;
                }
                if tx.send((i, times.clone(), decoder.frame(i))).is_err() {
                    break;
                }
            }
        });
        let saved = Rc::new(data);
        let current = Snapshot {
            data: saved.clone(),
            frame,
            selected: None,
        };
        let mut d = Self {
            times: FrameTimes::nominal(&media),
            media,
            out,
            current,
            saved,
            undo: vec![],
            redo: vec![],
            pixbuf: None,
            pending: None,
            requests,
            results,
        };
        d.request(frame);
        Ok(d)
    }
    pub fn dirty(&self) -> bool {
        !Rc::ptr_eq(&self.current.data, &self.saved)
    }
    pub fn mark_saved(&mut self, out: PathBuf) {
        self.saved = self.current.data.clone();
        self.out = out;
    }
    pub fn replace(&mut self, data: Annotations, out: PathBuf) {
        self.current.data = Rc::new(data);
        self.current.selected = None;
        self.mark_saved(out);
        self.undo.clear();
        self.redo.clear();
    }
    pub fn target(&self) -> usize {
        self.pending.unwrap_or(self.current.frame)
    }
    pub fn request(&mut self, frame: usize) {
        if self.pending == Some(frame) {
            return;
        }
        if self
            .pixbuf
            .as_ref()
            .is_some_and(|(index, _)| *index == frame)
        {
            self.pending = None;
            return;
        }
        self.pending = Some(frame);
        let _ = self.requests.send(frame);
    }
    pub fn poll(&mut self) -> Result<bool> {
        while let Ok((index, times, result)) = self.results.try_recv() {
            if self.pending == Some(index) {
                self.pending = None;
                let img = result?;
                let (w, h) = (img.width() as i32, img.height() as i32);
                // Commit pixels, annotations and playback position together on the GTK thread.
                self.times = times;
                self.current.frame = index;
                self.pixbuf = Some((
                    index,
                    Pixbuf::from_bytes(
                        &glib::Bytes::from_owned(img.into_raw()),
                        Colorspace::Rgb,
                        false,
                        8,
                        w,
                        h,
                        w * 3,
                    ),
                ));
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub fn edit(&mut self, change: impl FnOnce(&mut Annotations, usize, &mut Option<u64>)) {
        let old = self.current.clone();
        change(
            Rc::make_mut(&mut self.current.data),
            self.current.frame,
            &mut self.current.selected,
        );
        if self.current.data == old.data {
            self.current.data = old.data;
            return;
        }
        self.current.selected = self
            .current
            .selected
            .filter(|i| self.current.data.tracks.contains_key(i));
        self.undo.push(old);
        if self.undo.len() > 40 {
            self.undo.remove(0);
        }
        self.redo.clear();
    }
    pub fn restore(&mut self, redo: bool) {
        let (from, to) = if redo {
            (&mut self.redo, &mut self.undo)
        } else {
            (&mut self.undo, &mut self.redo)
        };
        if let Some(other) = from.pop() {
            to.push(std::mem::replace(&mut self.current, other));
            self.request(self.current.frame);
        }
    }
    pub fn size(&self) -> (u32, u32) {
        self.media.size(self.current.frame)
    }
    pub fn selected(&self) -> Option<(u64, &Track)> {
        let id = self.current.selected?;
        Some((id, self.current.data.tracks.get(&id)?))
    }
    pub fn selected_box(&self) -> Option<Annotation> {
        self.selected()?.1.boxes.get(&self.current.frame).copied()
    }
}
