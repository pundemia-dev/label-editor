use crate::{
    formats::{self, Export},
    inference::{Engine, Options},
    media::Decoder,
    model::*,
    tracker::{self, Tracker, Tracking},
};
use anyhow::{Result, ensure};
use clap::Parser;
use image::{Rgb, RgbImage, imageops};
use std::{
    fs,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

#[derive(Clone, Debug, Parser)]
pub struct Batch {
    #[command(flatten)]
    pub detector: Options,
    #[command(flatten)]
    pub tracking: Tracking,
    #[command(flatten)]
    pub export: Export,
    #[arg(long)]
    pub no_preview: bool,
    #[arg(long, default_value_t = 960)]
    pub preview_max_height: u32,
    #[arg(long)]
    pub overwrite: bool,
}
impl Default for Batch {
    fn default() -> Self {
        Self::parse_from(["label-autolabel"])
    }
}
impl Batch {
    pub fn run(
        &self,
        m: &Media,
        out: &Path,
        progress: impl Fn(usize, usize) -> Result<()>,
    ) -> Result<Annotations> {
        ensure!(
            self.overwrite || !out.exists() || fs::read_dir(out)?.next().is_none(),
            "Папка не пуста: {}",
            out.display()
        );
        let opt = &self.detector;
        let t = &self.tracking;
        ensure!(
            t.stride > 0 && t.batch_size > 0 && opt.imgsz > 0,
            "Шаг, размер батча и imgsz должны быть положительными"
        );
        let mut engine = Engine::detector(opt)?;
        let mut data = Annotations {
            classes: engine.classes.clone(),
            ..Default::default()
        };
        let mut decoder = Decoder::new(m);
        let mut tracker = Tracker::default();
        let mut flow = vec![];
        let mut prev: Option<Vec<u8>> = None;
        let mut last_cut: Option<Vec<u8>> = None;
        let mut cut = false;
        let mut images = vec![];
        let mut indices = vec![];
        let total = if self.no_preview {
            m.frames
        } else {
            m.frames * 2
        };
        for i in 0..m.frames {
            progress(i, total)?;
            let img = decoder.frame(i)?;
            if m.video && (t.background_filter || t.cut_threshold > 0.) {
                let gray: Vec<_> = (0..96)
                    .flat_map(|y| (0..160).map(move |x| (x, y)))
                    .map(|(x, y)| {
                        let [r, g, b] = img.get_pixel(x * m.width / 160, y * m.height / 96).0;
                        ((r as u16 * 3 + g as u16 * 6 + b as u16) / 10) as u8
                    })
                    .collect();
                if t.background_filter
                    && let Some(p) = prev.as_ref()
                {
                    flow.push(tracker::motion(p, &gray, m.width, m.height));
                }
                if t.cut_threshold > 0. && i % t.cut_check_stride.max(1) == 0 {
                    if let Some(p) = last_cut.as_ref() {
                        let distance = gray
                            .iter()
                            .zip(p)
                            .map(|(&a, &b)| a.abs_diff(b) as f64)
                            .sum::<f64>()
                            / gray.len() as f64;
                        if distance > t.cut_threshold {
                            cut = true;
                        }
                    }
                    last_cut = Some(gray.clone());
                }
                prev = Some(gray);
            }
            if !m.video || i % t.stride == 0 || i + 1 == m.frames {
                images.push(img);
                indices.push((i, std::mem::take(&mut cut)));
            }
            if images.len() >= t.batch_size || i + 1 == m.frames || !m.video {
                if images.is_empty() {
                    continue;
                }
                let results = engine.detect(
                    &images,
                    opt,
                    if m.video { opt.conf } else { opt.image_conf },
                )?;
                for ((idx, reset), found) in indices.drain(..).zip(results) {
                    if reset {
                        tracker.cut();
                    }
                    if m.video {
                        tracker.update(idx, found, m.fps, t);
                    } else {
                        for d in found {
                            data.put(
                                data.next_id(),
                                idx,
                                &d.label,
                                Annotation {
                                    rect: d.rect,
                                    score: d.score,
                                    interpolated: false,
                                },
                            );
                        }
                    }
                }
                images.clear();
            }
        }
        drop(engine);
        drop(decoder);
        if m.video {
            data.tracks = tracker.finish(m.fps, t, &flow);
        }
        progress(m.frames, total)?;
        formats::save(out, m, &data, &self.export)?;
        if !self.no_preview {
            preview(m, out, &data, self.preview_max_height, |i| {
                progress(m.frames + i, total)
            })?;
        }
        progress(total, total)?;
        Ok(data)
    }
}
fn draw(img: &mut RgbImage, r: Rect, id: u64) {
    let (a, b, c) = color(id);
    let color = Rgb([(a * 255.) as u8, (b * 255.) as u8, (c * 255.) as u8]);
    let (x, y) = (r.x1 as u32, r.y1 as u32);
    let (end, bottom) = (
        (r.x2 as u32).saturating_sub(1),
        (r.y2 as u32).saturating_sub(1),
    );
    for i in x..=end {
        img.put_pixel(i, y, color);
        img.put_pixel(i, bottom, color);
    }
    for j in y..=bottom {
        img.put_pixel(x, j, color);
        img.put_pixel(end, j, color);
    }
}
fn preview(
    m: &Media,
    out: &Path,
    data: &Annotations,
    max_h: u32,
    progress: impl Fn(usize) -> Result<()>,
) -> Result<()> {
    let mut decoder = Decoder::new(m);
    let mut proc = if m.video {
        let size = format!("{}x{}", m.width, m.height);
        let h = if max_h == 0 {
            m.height
        } else {
            m.height.min(max_h)
        }
        .max(2)
            / 2
            * 2;
        Some(
            Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    &size,
                    "-framerate",
                    &m.fps.to_string(),
                    "-i",
                    "pipe:0",
                    "-vf",
                    &format!("scale=-2:{h}"),
                    "-pix_fmt",
                    "yuv420p",
                ])
                .arg(out.join("preview.mp4"))
                .stdin(Stdio::piped())
                .spawn()?,
        )
    } else {
        fs::create_dir_all(out.join("previews"))?;
        None
    };
    let result: Result<()> = (|| {
        for i in 0..m.frames {
            progress(i)?;
            let mut img = decoder.frame(i)?;
            let (w, h) = img.dimensions();
            for (id, _, a) in data.at(i) {
                draw(&mut img, a.rect.clipped(w, h), id);
            }
            if let Some(p) = &mut proc {
                p.stdin.as_mut().unwrap().write_all(img.as_raw())?;
            } else {
                if max_h > 0 && img.height() > max_h {
                    img = imageops::thumbnail(
                        &img,
                        (img.width() * max_h / img.height()).max(1),
                        max_h,
                    );
                }
                img.save(out.join("previews").join(format!(
                    "{}.jpg",
                    m.images.get(i).expect("still image").stem
                )))?;
            }
        }
        Ok(())
    })();
    if let Some(mut p) = proc {
        let status = p.wait()?;
        ensure!(status.success(), "Ошибка записи предпросмотра");
    }
    result
}
