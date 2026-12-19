use std::{collections::BTreeMap, path::PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub struct Media {
    pub path: PathBuf,
    pub video: bool,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frames: usize,
    pub images: Vec<ImageInfo>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImageInfo {
    pub path: PathBuf,
    pub name: String,
    pub stem: String,
    pub width: u32,
    pub height: u32,
}

impl Media {
    pub fn size(&self, frame: usize) -> (u32, u32) {
        self.images
            .get(frame)
            .map_or((self.width, self.height), |i| (i.width, i.height))
    }
    pub fn name(&self) -> String {
        let name = if self.path.is_dir() {
            self.path.file_name()
        } else {
            self.path.file_stem()
        };
        name.unwrap_or_default().to_string_lossy().into_owned()
    }
    pub fn output(&self) -> PathBuf {
        if self.path.is_dir() {
            self.path.join("autolabel")
        } else {
            self.path
                .with_file_name(format!("{}_autolabel", self.name()))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x1: f64,
    pub y1: f64,
    pub x2: f64,
    pub y2: f64,
}

impl Rect {
    pub fn between(a: (f64, f64), b: (f64, f64)) -> Self {
        Self {
            x1: a.0.min(b.0),
            y1: a.1.min(b.1),
            x2: a.0.max(b.0),
            y2: a.1.max(b.1),
        }
    }
    pub fn width(self) -> f64 {
        self.x2 - self.x1
    }
    pub fn height(self) -> f64 {
        self.y2 - self.y1
    }
    pub fn center(self) -> (f64, f64) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }
    pub fn contains(self, (x, y): (f64, f64)) -> bool {
        (self.x1..=self.x2).contains(&x) && (self.y1..=self.y2).contains(&y)
    }
    pub fn clipped(self, w: u32, h: u32) -> Self {
        let (w, h) = (w.max(1) as f64, h.max(1) as f64);
        let x1 = self.x1.clamp(0., w - 1.);
        let y1 = self.y1.clamp(0., h - 1.);
        Self {
            x1,
            y1,
            x2: self.x2.clamp(x1 + 1., w),
            y2: self.y2.clamp(y1 + 1., h),
        }
    }
    pub fn iou(self, b: Self) -> f64 {
        let overlap = (self.x2.min(b.x2) - self.x1.max(b.x1)).max(0.)
            * (self.y2.min(b.y2) - self.y1.max(b.y1)).max(0.);
        overlap / (self.width() * self.height() + b.width() * b.height() - overlap).max(1e-9)
    }
    pub fn lerp(self, b: Self, t: f64) -> Self {
        let f = |a: f64, b: f64| a + (b - a) * t;
        Self {
            x1: f(self.x1, b.x1),
            y1: f(self.y1, b.y1),
            x2: f(self.x2, b.x2),
            y2: f(self.y2, b.y2),
        }
    }
    fn affinity(self, other: Self) -> f64 {
        let iou = self.iou(other);
        if iou >= 0.15 {
            return 1. + iou;
        }
        let (x, y) = self.center();
        let (a, b) = other.center();
        let diag = 0.5 * (self.width().hypot(self.height()) + other.width().hypot(other.height()));
        (0.8 - (x - a).hypot(y - b) / diag.max(1.)).max(0.) * 0.625
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub rect: Rect,
    pub label: String,
    pub score: f64,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Annotation {
    pub rect: Rect,
    pub score: f64,
    pub interpolated: bool,
}
impl Annotation {
    pub fn manual(rect: Rect) -> Self {
        Self {
            rect,
            score: 1.,
            interpolated: false,
        }
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub label: String,
    pub boxes: BTreeMap<usize, Annotation>,
}
impl Track {
    pub fn fill_gaps(&mut self) {
        let keys: Vec<_> = self.boxes.iter().map(|(&f, &a)| (f, a)).collect();
        for pair in keys.windows(2) {
            let ((l, a), (r, b)) = (pair[0], pair[1]);
            for f in l + 1..r {
                let t = (f - l) as f64 / (r - l) as f64;
                self.boxes.insert(
                    f,
                    Annotation {
                        rect: a.rect.lerp(b.rect, t),
                        score: a.score + (b.score - a.score) * t,
                        interpolated: true,
                    },
                );
            }
        }
    }
}

// An image box is a one-frame track. Its ID is unique within the project,
// but does not appear in the still-image exchange formats.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Annotations {
    pub classes: Vec<String>,
    pub tracks: BTreeMap<u64, Track>,
}
#[derive(Copy, Clone, PartialEq, Eq)]
pub enum Target {
    Auto,
    Into,
    New,
}

impl Annotations {
    pub fn ensure_class(&mut self, label: &str) {
        if !label.is_empty() && !self.classes.iter().any(|c| c == label) {
            self.classes.push(label.to_owned())
        }
    }
    pub fn at(&self, frame: usize) -> impl DoubleEndedIterator<Item = (u64, &str, Annotation)> {
        self.tracks
            .iter()
            .filter_map(move |(&id, t)| Some((id, t.label.as_str(), *t.boxes.get(&frame)?)))
    }
    pub fn next_id(&self) -> u64 {
        self.tracks
            .last_key_value()
            .and_then(|(id, _)| id.checked_add(1))
            .unwrap_or_else(|| (0..).find(|i| !self.tracks.contains_key(i)).unwrap())
    }
    pub fn put(&mut self, id: u64, frame: usize, label: &str, ann: Annotation) {
        self.ensure_class(label);
        let track = self.tracks.entry(id).or_insert_with(|| Track {
            label: label.into(),
            boxes: BTreeMap::new(),
        });
        if track.label != label {
            track.label = label.into();
        }
        track.boxes.insert(frame, ann);
    }
    pub fn remove(&mut self, id: u64, frame: usize) {
        if let Some(t) = self.tracks.get_mut(&id) {
            t.boxes.remove(&frame);
            if t.boxes.is_empty() {
                self.tracks.remove(&id);
            }
        }
    }
    pub fn reassign(&mut self, id: u64, new: u64, frame: usize, following: bool) {
        if id == new {
            return;
        }
        let Some(t) = self.tracks.get_mut(&id) else {
            return;
        };
        if !t.boxes.contains_key(&frame) {
            return;
        }
        let label = t.label.clone();
        let moved = if following {
            t.boxes.split_off(&frame)
        } else {
            BTreeMap::from([(frame, t.boxes.remove(&frame).unwrap())])
        };
        if t.boxes.is_empty() {
            self.tracks.remove(&id);
        }
        self.tracks
            .entry(new)
            .or_insert_with(|| Track {
                label,
                boxes: BTreeMap::new(),
            })
            .boxes
            .extend(moved);
    }
    pub fn detect(
        &mut self,
        frame: usize,
        roi: Rect,
        mut found: Vec<Detection>,
        target: Target,
        replace: bool,
        selected: Option<u64>,
    ) {
        found.retain(|d| roi.contains(d.rect.center()));
        let mut next = self.next_id();
        let mut affected: BTreeMap<_, _> = self
            .at(frame)
            .filter(|(_, _, a)| roi.contains(a.rect.center()))
            .map(|(i, _, a)| (i, a.rect))
            .collect();
        let mut used = vec![false; found.len()];
        let matching = target == Target::Into || (target == Target::Auto && replace);
        if matching {
            let mut pairs = Vec::new();
            for (&id, &old) in &affected {
                for (idx, d) in found.iter().enumerate() {
                    let score = old.affinity(d.rect);
                    if score > 0. {
                        pairs.push((Some(id) == selected, score, id, idx));
                    }
                }
            }
            pairs.sort_by(|a, b| b.partial_cmp(a).unwrap());
            for (_, _, id, idx) in pairs {
                if !used[idx] && affected.remove(&id).is_some() {
                    let d = &found[idx];
                    self.put(
                        id,
                        frame,
                        &d.label,
                        Annotation {
                            rect: d.rect,
                            score: d.score,
                            interpolated: false,
                        },
                    );
                    used[idx] = true;
                }
            }
            if let Some(id) = selected {
                affected.remove(&id);
            }
        }
        if replace {
            for id in affected.into_keys() {
                self.remove(id, frame);
            }
        }
        if target != Target::Into {
            for (d, used) in found.into_iter().zip(used) {
                if used
                    || (!matching && self.at(frame).any(|(_, _, a)| a.rect.affinity(d.rect) > 0.))
                {
                    continue;
                }
                self.put(
                    next,
                    frame,
                    &d.label,
                    Annotation {
                        rect: d.rect,
                        score: d.score,
                        interpolated: false,
                    },
                );
                next = self.next_id();
            }
        }
    }
}

pub fn color(id: u64) -> (f64, f64, f64) {
    const COLORS: [(u8, u8, u8); 12] = [
        (85, 200, 255),
        (255, 167, 84),
        (87, 224, 163),
        (243, 126, 180),
        (200, 146, 255),
        (255, 217, 92),
        (96, 221, 223),
        (255, 116, 112),
        (173, 232, 99),
        (144, 169, 255),
        (255, 191, 209),
        (205, 190, 126),
    ];
    let (r, g, b) = COLORS[id as usize % COLORS.len()];
    (r as f64 / 255., g as f64 / 255., b as f64 / 255.)
}
