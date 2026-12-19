use crate::model::{ImageInfo, Media};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use std::{
    collections::HashSet,
    io::Read,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::Arc,
};

pub fn kind(p: &Path) -> Option<bool> {
    match p.extension()?.to_str()?.to_lowercase().as_str() {
        "mp4" | "m4v" | "mkv" | "avi" | "mov" | "webm" => Some(true),
        "bmp" | "jpg" | "jpeg" | "png" | "tif" | "tiff" | "webp" => Some(false),
        _ => None,
    }
}

pub fn scan(dir: &Path, recursive: bool) -> Result<Vec<PathBuf>> {
    let mut files = vec![];
    for entry in walkdir::WalkDir::new(dir).max_depth(if recursive { usize::MAX } else { 1 }) {
        let entry = entry?;
        if entry.path().is_file() && kind(entry.path()).is_some() {
            files.push(entry.into_path());
        }
    }
    files.sort();
    Ok(files)
}

pub fn open(path: &Path) -> Result<Media> {
    let path = path
        .canonicalize()
        .with_context(|| path.display().to_string())?;
    if path.is_dir() {
        let files = scan(&path, false)?;
        return images(path, files);
    }
    if kind(&path) != Some(true) {
        return images(path.clone(), vec![path]);
    }
    let probe = |count: bool| -> Result<serde_json::Value> {
        let mut cmd = Command::new("ffprobe");
        if count {
            cmd.arg("-count_frames");
        }
        let output = cmd
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
            ])
            .arg(&path)
            .output()
            .context("Для видео установите FFmpeg с ffprobe")?;
        ensure!(
            output.status.success(),
            "ffprobe: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut v: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        Ok(v["streams"][0].take())
    };
    let s = probe(false)?;
    let mut width = s["width"].as_u64().unwrap_or(0) as u32;
    let mut height = s["height"].as_u64().unwrap_or(0) as u32;
    ensure!(width > 0 && height > 0, "Видеодорожка не найдена");
    if s["side_data_list"].as_array().is_some_and(|a| {
        a.iter()
            .any(|d| d["rotation"].as_i64().unwrap_or(0) % 180 != 0)
    }) {
        std::mem::swap(&mut width, &mut height);
    }
    let rate = |k: &str| -> Option<f64> {
        let (a, b) = s[k].as_str()?.split_once('/')?;
        let r = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
        (r.is_finite() && r > 0.).then_some(r)
    };
    let fps = rate("avg_frame_rate")
        .or_else(|| rate("r_frame_rate"))
        .unwrap_or(30.);
    let frames = match s["nb_frames"]
        .as_str()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        Some(n) => n,
        None => probe(true)?["nb_read_frames"]
            .as_str()
            .unwrap_or("0")
            .parse()?,
    };
    ensure!(frames > 0, "В видео нет кадров");
    Ok(Media {
        path,
        video: true,
        width,
        height,
        fps,
        frames,
        images: vec![],
    })
}

pub fn images(path: PathBuf, files: Vec<PathBuf>) -> Result<Media> {
    let mut used = HashSet::new();
    let mut images = vec![];
    for file in files {
        if kind(&file) != Some(false) {
            continue;
        }
        let Ok((width, height)) = image::image_dimensions(&file) else {
            continue;
        };
        let base = file.file_stem().unwrap_or_default().to_string_lossy();
        let mut stem = base.to_string();
        let mut suffix = 2;
        while !used.insert(stem.clone()) {
            stem = format!("{base}_{suffix}");
            suffix += 1;
        }
        let name = format!("{}.{}", stem, file.extension().unwrap().to_string_lossy());
        images.push(ImageInfo {
            path: file,
            stem,
            name,
            width,
            height,
        });
    }
    let first = images.first().context("Нет поддерживаемых изображений")?;
    Ok(Media {
        path,
        video: false,
        width: first.width,
        height: first.height,
        fps: 1.,
        frames: images.len(),
        images,
    })
}

/// Presentation times relative to the first video frame, plus the exclusive end.
/// Use the nominal rate when the container has missing or ambiguous timestamps.
#[derive(Clone)]
pub struct FrameTimes {
    pts: Arc<[f64]>,
    fps: f64,
    pub frames: usize,
}
impl FrameTimes {
    pub fn nominal(media: &Media) -> Self {
        Self {
            pts: Arc::default(),
            fps: media.fps,
            frames: media.frames,
        }
    }
    fn probe(media: &Media) -> Self {
        let mut clock = Self::nominal(media);
        if media.video
            && let Ok(out) = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=pts_time,duration_time",
                    "-of",
                    "csv=p=0",
                ])
                .arg(&media.path)
                .output()
            && out.status.success()
        {
            clock.set_pts(&String::from_utf8_lossy(&out.stdout));
        }
        clock
    }
    fn set_pts(&mut self, csv: &str) {
        let mut packets: Vec<(f64, Option<f64>)> = csv
            .lines()
            .filter_map(|line| {
                let mut fields = line.split(',');
                let pts = fields.next()?.parse::<f64>().ok()?;
                let duration = fields.next().and_then(|v| v.parse().ok());
                pts.is_finite().then_some((pts, duration))
            })
            .collect();
        packets.sort_by(|a, b| a.0.total_cmp(&b.0));
        if packets.len() != self.frames
            || packets.is_empty()
            || packets.windows(2).any(|p| p[0].0 >= p[1].0)
        {
            return;
        }
        let start = packets[0].0;
        let (last, duration) = packets[self.frames - 1];
        let duration = duration
            .filter(|v| v.is_finite() && *v > 0.)
            .unwrap_or(1. / self.fps);
        self.pts = packets
            .into_iter()
            .map(|(pts, _)| pts - start)
            .chain([last - start + duration])
            .collect();
    }
    pub fn time(&self, frame: usize) -> f64 {
        self.pts
            .get(frame)
            .copied()
            .unwrap_or_else(|| frame as f64 / self.fps)
    }
    pub fn duration(&self) -> f64 {
        self.time(self.frames)
    }
    pub fn frame_at(&self, seconds: f64) -> usize {
        // Account for rounding when mapping a tick through screen coordinates and back.
        let seconds = seconds + 1e-9;
        let index = if self.pts.is_empty() {
            (seconds * self.fps).floor() as usize
        } else {
            self.pts
                .partition_point(|&t| t <= seconds)
                .saturating_sub(1)
        };
        index.min(self.frames - 1)
    }
}

pub struct Decoder {
    media: Media,
    process: Option<Child>,
    next: usize,
    times: Option<FrameTimes>,
}
impl Decoder {
    pub fn new(media: &Media) -> Self {
        Self {
            media: media.clone(),
            process: None,
            next: 0,
            times: None,
        }
    }
    fn stop(&mut self) {
        if let Some(mut p) = self.process.take() {
            let _ = p.kill();
            let _ = p.wait();
        }
    }
    pub fn frame_times(&mut self) -> FrameTimes {
        self.times
            .get_or_insert_with(|| FrameTimes::probe(&self.media))
            .clone()
    }
    // Index presentation timestamps lazily. Seeking by average fps drifts on phone footage.
    fn seek(&mut self, index: usize) -> Result<()> {
        self.stop();
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error", "-nostdin"]);
        self.next = 0;
        if index > 0 {
            let times = self.frame_times();
            if !times.pts.is_empty() {
                let start = (times.time(index) + times.time(index - 1)) * 0.5;
                cmd.arg("-ss").arg(format!("{start:.8}"));
                self.next = index;
            }
        }
        self.process = Some(
            cmd.arg("-i")
                .arg(&self.media.path)
                .args([
                    "-map",
                    "0:v:0",
                    "-fps_mode",
                    "passthrough",
                    "-pix_fmt",
                    "rgb24",
                    "-f",
                    "rawvideo",
                    "pipe:1",
                ])
                .stdout(Stdio::piped())
                .spawn()
                .context("Не удалось запустить ffmpeg")?,
        );
        Ok(())
    }
    pub fn frame(&mut self, index: usize) -> Result<RgbImage> {
        ensure!(index < self.media.frames, "Нет кадра {index}");
        if !self.media.video {
            return Ok(image::open(&self.media.images[index].path)?.into_rgb8());
        }
        if self.process.is_none() || index < self.next || index - self.next > 20 {
            self.seek(index)?;
        }
        let mut img = RgbImage::new(self.media.width, self.media.height);
        while self.next <= index {
            if let Err(e) = self
                .process
                .as_mut()
                .unwrap()
                .stdout
                .as_mut()
                .unwrap()
                .read_exact(img.as_mut())
            {
                self.stop();
                return Err(e).context(format!("Не прочитан кадр {index}"));
            }
            self.next += 1;
        }
        Ok(img)
    }
}
impl Drop for Decoder {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn variable_frame_intervals() {
        let mut clock = FrameTimes {
            pts: Arc::default(),
            fps: 25.,
            frames: 4,
        };
        clock.set_pts("1.0,0.04\n1.2,0.04\n1.04,0.16\n1.24,0.02");
        assert_eq!(clock.frame_at(0.039), 0);
        assert_eq!(clock.frame_at(0.04), 1);
        assert_eq!(clock.frame_at(0.19), 1);
        assert_eq!(clock.frame_at(0.2), 2);
        assert_eq!(clock.frame_at(0.26), 3);
        assert!((clock.duration() - 0.26).abs() < 1e-8);
    }
    #[test]
    fn video_seek() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("test.mp4");
        let status = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x96:rate=10:duration=1",
                "-c:v",
                "mpeg4",
            ])
            .arg(&path)
            .status()?;
        assert!(status.success());
        let m = open(&path)?;
        assert_eq!(m.frames, 10);
        let mut d = Decoder::new(&m);
        assert_eq!(d.frame_times().pts.len(), 11);
        let frames = (0..10).map(|i| d.frame(i)).collect::<Result<Vec<_>>>()?;
        for i in [3, 0, 9, 1] {
            assert_eq!(d.frame(i)?, frames[i]);
        }
        Ok(())
    }
}
