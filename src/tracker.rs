use crate::model::*;
use std::collections::BTreeMap;

#[derive(Clone, Debug, clap::Args)]
pub struct Tracking {
    #[arg(long, default_value_t = 1)]
    pub stride: usize,
    #[arg(long, default_value_t = 4)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 0.5)]
    max_age_seconds: f64,
    #[arg(long, default_value_t = 0.25)]
    max_gap_seconds: f64,
    #[arg(long, default_value_t = 3)]
    min_hits: usize,
    #[arg(long, default_value_t = 0.1)]
    min_duration_seconds: f64,
    #[arg(long, default_value_t = 0.12)]
    min_track_conf: f64,
    #[arg(long, default_value_t = 0.1)]
    new_track_conf: f64,
    #[arg(long, default_value_t = 3.)]
    gate_scale: f64,
    #[arg(long, default_value_t = 40.)]
    min_gate: f64,
    #[arg(long)]
    pub background_filter: bool,
    #[arg(long, default_value_t = 3.)]
    background_max_speed: f64,
    #[arg(long, default_value_t = 40.)]
    background_min_diagonal: f64,
    #[arg(long, default_value_t = 0.3)]
    background_max_conf: f64,
    #[arg(long, default_value_t = 100.)]
    background_huge_diagonal: f64,
    #[arg(long, default_value_t = 35.)]
    pub cut_threshold: f64,
    #[arg(long, default_value_t = 1)]
    pub cut_check_stride: usize,
}

// Rectangular Hungarian assignment. The smaller side supplies the rows.
fn assign(a: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let rows = a.len();
    let cols = a.first().map_or(0, Vec::len);
    let (n, m) = (rows.min(cols), rows.max(cols));
    let pair = |i: usize, j: usize| {
        if rows <= cols {
            (i - 1, j - 1)
        } else {
            (j - 1, i - 1)
        }
    };
    let mut u = vec![0.; n + 1];
    let mut v = vec![0.; m + 1];
    let mut p = vec![0; m + 1];
    let mut prev = vec![0; m + 1];
    for row in 1..=n {
        p[0] = row;
        let mut j = 0;
        let mut used = vec![false; m + 1];
        let mut dist = vec![f64::INFINITY; m + 1];
        loop {
            used[j] = true;
            let i = p[j];
            let mut delta = f64::INFINITY;
            let mut next = 0;
            for k in 1..=m {
                if used[k] {
                    continue;
                }
                let (r, c) = pair(i, k);
                let cost = a[r][c] - u[i] - v[k];
                if cost < dist[k] {
                    dist[k] = cost;
                    prev[k] = j;
                }
                if dist[k] < delta {
                    delta = dist[k];
                    next = k;
                }
            }
            for k in 0..=m {
                if used[k] {
                    u[p[k]] += delta;
                    v[k] -= delta;
                } else {
                    dist[k] -= delta;
                }
            }
            j = next;
            if p[j] == 0 {
                break;
            }
        }
        while j != 0 {
            p[j] = p[prev[j]];
            j = prev[j];
        }
    }
    (1..=m)
        .filter(|&j| p[j] != 0)
        .map(|j| pair(p[j], j))
        .filter(|&(i, j)| a[i][j] < 1.)
        .collect()
}
#[derive(Default)]
pub struct Tracker {
    active: Vec<(Track, f64, f64)>,
    done: Vec<Track>,
}
impl Tracker {
    pub fn cut(&mut self) {
        self.done.extend(self.active.drain(..).map(|a| a.0));
    }
    pub fn update(&mut self, f: usize, dets: Vec<Detection>, fps: f64, o: &Tracking) {
        let age = o
            .stride
            .saturating_mul(2)
            .max((o.max_age_seconds * fps).round() as usize);
        for item in std::mem::take(&mut self.active) {
            if f - item.0.boxes.last_key_value().unwrap().0 > age {
                self.done.push(item.0);
            } else {
                self.active.push(item);
            }
        }
        let mut costs = vec![];
        for (t, vx, vy) in &self.active {
            let (&last, a) = t.boxes.last_key_value().unwrap();
            let dt = (f - last) as f64;
            let mut r = a.rect;
            r.x1 += vx * dt;
            r.x2 += vx * dt;
            r.y1 += vy * dt;
            r.y2 += vy * dt;
            let gate = o
                .min_gate
                .max(o.gate_scale * r.width().max(r.height()))
                .max(1.);
            let (x, y) = r.center();
            costs.push(
                dets.iter()
                    .map(|d| {
                        let (a, b) = d.rect.center();
                        let dist = (x - a).hypot(y - b);
                        if t.label != d.label || dist > gate {
                            1.
                        } else {
                            0.5 * (1. - r.iou(d.rect)) + 0.45 * dist / gate
                        }
                    })
                    .collect(),
            );
        }
        let ann = |d: &Detection| Annotation {
            rect: d.rect,
            score: d.score,
            interpolated: false,
        };
        let mut used = vec![false; dets.len()];
        for (i, j) in assign(&costs) {
            let (t, vx, vy) = &mut self.active[i];
            let d = &dets[j];
            let (&last, a) = t.boxes.last_key_value().unwrap();
            let dt = (f - last) as f64;
            let (x, y) = a.rect.center();
            let (nx, ny) = d.rect.center();
            *vx = 0.5 * (*vx + (nx - x) / dt);
            *vy = 0.5 * (*vy + (ny - y) / dt);
            t.boxes.insert(f, ann(d));
            used[j] = true;
        }
        for (d, used) in dets.into_iter().zip(used) {
            if !used && d.score >= o.new_track_conf {
                self.active.push((
                    Track {
                        boxes: BTreeMap::from([(f, ann(&d))]),
                        label: d.label,
                    },
                    0.,
                    0.,
                ));
            }
        }
    }
    pub fn finish(mut self, fps: f64, o: &Tracking, flow: &[(f64, f64)]) -> BTreeMap<u64, Track> {
        self.cut();
        let gap = o
            .stride
            .saturating_mul(2)
            .max((o.max_gap_seconds * fps).round() as usize);
        let mut kept = vec![];
        for t in self.done {
            let obs: Vec<_> = t.boxes.into_iter().collect();
            for part in obs.chunk_by(|a, b| b.0 - a.0 <= gap) {
                let span = part.last().unwrap().0 - part[0].0 + 1;
                let mean = part.iter().map(|a| a.1.score).sum::<f64>() / part.len() as f64;
                if part.len() < o.min_hits
                    || span as f64 / fps < o.min_duration_seconds
                    || mean < o.min_track_conf
                {
                    continue;
                }
                let mut track = Track {
                    label: t.label.clone(),
                    boxes: part.iter().copied().collect(),
                };
                track.fill_gaps();
                if o.background_filter && mean <= o.background_max_conf {
                    let mut speeds = vec![];
                    let mut sizes = vec![];
                    for (&f, a) in &track.boxes {
                        sizes.push(a.rect.width().hypot(a.rect.height()));
                        if let (Some(b), Some(&(dx, dy))) = (track.boxes.get(&(f + 1)), flow.get(f))
                        {
                            let (x, y) = a.rect.center();
                            let (nx, ny) = b.rect.center();
                            speeds.push((nx - x - dx).hypot(ny - y - dy));
                        }
                    }
                    let diag = median(sizes);
                    if diag >= o.background_huge_diagonal
                        || (diag >= o.background_min_diagonal
                            && median(speeds) <= o.background_max_speed)
                    {
                        continue;
                    }
                }
                kept.push(track);
            }
        }
        let key = |t: &Track| {
            let (&f, a) = t.boxes.first_key_value().unwrap();
            (f, a.rect.center())
        };
        kept.sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap());
        (0..).zip(kept).collect()
    }
}
fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::INFINITY;
    }
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) * 0.5
}

// Robust translation estimate from a grid of textured patches on downsampled frames.
pub fn motion(a: &[u8], b: &[u8], w: u32, h: u32) -> (f64, f64) {
    let mut xs = vec![];
    let mut ys = vec![];
    for y in (8..88).step_by(12) {
        for x in (8..152).step_by(12) {
            let mut best = (u32::MAX, 0, 0);
            let mut texture = 0;
            for dy in -4i32..=4 {
                for dx in -4i32..=4 {
                    let mut err = 0;
                    for row in 0..5 {
                        for col in 0..5 {
                            let i = (y + row) * 160 + x + col;
                            let j = i + dy * 160 + dx;
                            err += a[i as usize].abs_diff(b[j as usize]) as u32;
                            if dx == 0 && dy == 0 {
                                texture += a[i as usize].abs_diff(a[i as usize + 1]) as u32;
                            }
                        }
                    }
                    if err < best.0
                        || (err == best.0
                            && dx.abs() + dy.abs() < i32::abs(best.1) + i32::abs(best.2))
                    {
                        best = (err, dx, dy);
                    }
                }
            }
            if texture > 80 {
                xs.push(best.1 as f64);
                ys.push(best.2 as f64);
            }
        }
    }
    if xs.is_empty() {
        (0., 0.)
    } else {
        (median(xs) * w as f64 / 160., median(ys) * h as f64 / 96.)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optimal_pairs() {
        let pairs = assign(&[vec![0.1, 0.2], vec![0.15, 1.], vec![1., 1.]]);
        assert_eq!(pairs, vec![(0, 1), (1, 0)]);
        assert!(assign(&[vec![]]).is_empty());
    }
}
