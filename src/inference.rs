use crate::model::{Detection, Rect};
use anyhow::{Context, Result, bail, ensure};
use image::{RgbImage, imageops::crop_imm};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env,
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdout, Command, Stdio},
};

#[derive(Clone, Debug, clap::Args)]
pub struct Options {
    #[arg(long, default_value = "yolo26m.pt")]
    pub model: String,
    #[arg(long, default_value = "bird")]
    pub classes: String,
    #[arg(long, default_value_t = 0.05)]
    pub conf: f64,
    #[arg(long, default_value_t = 0.20)]
    pub image_conf: f64,
    #[arg(long, default_value_t = 1280)]
    pub imgsz: u32,
    #[arg(long, default_value = "cpu")]
    pub device: String,
    #[arg(long, default_value_t = 0.5)]
    pub iou: f64,
    #[arg(long, default_value_t = 0.5)]
    pub dedup_iou: f64,
    #[arg(long, default_value_t = 300)]
    pub max_det: u32,
    #[arg(long, default_value_t = 0)]
    pub tile_size: u32,
    #[arg(long, default_value_t = 0.25)]
    pub tile_overlap: f64,
    #[arg(long, default_value_t = 0.5)]
    pub tile_nms_iou: f64,
}
pub const MASKS: [(&str, &str); 5] = [
    ("MobileSAM", "mobile_sam.pt"),
    ("SAM 2.1 Tiny", "sam2.1_t.pt"),
    ("SAM 2.1 Small", "sam2.1_s.pt"),
    ("SAM 2.1 Base+", "sam2.1_b.pt"),
    ("SAM 2.1 Large", "sam2.1_l.pt"),
];

pub struct Engine {
    child: Child,
    reader: BufReader<ChildStdout>,
    device: String,
    ids: Vec<u32>,
    pub classes: Vec<String>,
}
impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Engine {
    fn new(model: &str, device: &str, sam: bool) -> Result<Self> {
        let python = env::var_os("LABEL_EDITOR_PYTHON").unwrap_or_else(|| "python3".into());
        let mut child = Command::new(python)
            .args(["-u", "-c", include_str!("ultralytics_bridge.py")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("Нужен Python с Ultralytics; задайте LABEL_EDITOR_PYTHON")?;
        let reader = BufReader::new(child.stdout.take().unwrap());
        let mut engine = Self {
            child,
            reader,
            device: String::new(),
            ids: vec![],
            classes: vec![],
        };
        let available = engine.receive()?;
        let auto = available.as_str().unwrap_or("cpu");
        engine.device = match device {
            "auto" | "GPU" | "GPU + CPU" | "" => {
                env::var("OBJ_DETECT_DEVICE").unwrap_or_else(|_| auto.into())
            }
            "CPU" => "cpu".into(),
            other => other.into(),
        };
        let result = engine.request(json!({"op":"load","model":model,"sam":sam}), &[])?;
        if !sam {
            let map: BTreeMap<u32, String> = serde_json::from_value(result)?;
            (engine.ids, engine.classes) = map.into_iter().unzip();
        }
        Ok(engine)
    }
    pub fn detector(o: &Options) -> Result<Self> {
        let mut engine = Self::new(&o.model, &o.device, false)?;
        if !o.classes.trim().eq_ignore_ascii_case("all") {
            let mut ids = vec![];
            let mut labels = vec![];
            for name in o
                .classes
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let i = engine
                    .classes
                    .iter()
                    .position(|c| c.eq_ignore_ascii_case(name))
                    .or_else(|| {
                        engine
                            .ids
                            .iter()
                            .position(|&id| Some(id) == name.parse().ok())
                    })
                    .with_context(|| {
                        format!(
                            "Нет класса «{name}» в модели: {}",
                            engine.classes.join(", ")
                        )
                    })?;
                if !ids.contains(&engine.ids[i]) {
                    ids.push(engine.ids[i]);
                    labels.push(engine.classes[i].clone());
                }
            }
            ensure!(!ids.is_empty(), "Укажите классы или all");
            engine.ids = ids;
            engine.classes = labels;
        }
        Ok(engine)
    }
    fn receive(&mut self) -> Result<Value> {
        let mut text = String::new();
        ensure!(
            self.reader.read_line(&mut text)? > 0,
            "Процесс Ultralytics завершился без ответа"
        );
        let reply: Value = serde_json::from_str(&text)?;
        if let Some(e) = reply["error"].as_str() {
            bail!("Ultralytics: {e}");
        }
        Ok(reply)
    }
    fn request(&mut self, mut args: Value, images: &[RgbImage]) -> Result<Value> {
        args["sizes"] = json!(images.iter().map(RgbImage::dimensions).collect::<Vec<_>>());
        let input = self.child.stdin.as_mut().unwrap();
        writeln!(input, "{args}")?;
        for img in images {
            input.write_all(img.as_raw())?;
        }
        input.flush()?;
        self.receive()
    }
    fn raw(&mut self, imgs: &[RgbImage], o: &Options, conf: f64) -> Result<Vec<Vec<Detection>>> {
        let reply=self.request(json!({"op":"detect","classes":self.ids,"device":self.device,"conf":conf,"iou":o.iou,"max_det":o.max_det,"imgsz":o.imgsz}),imgs)?;
        let results: Vec<Vec<[f64; 6]>> = serde_json::from_value(reply)?;
        ensure!(results.len() == imgs.len(), "Не все кадры распознаны");
        Ok(results
            .into_iter()
            .zip(imgs)
            .map(|(rows, img)| {
                rows.into_iter()
                    .filter_map(|[x1, y1, x2, y2, score, cls]| {
                        let label =
                            self.classes[self.ids.iter().position(|&id| id == cls as u32)?].clone();
                        Some(Detection {
                            label,
                            rect: Rect { x1, y1, x2, y2 }.clipped(img.width(), img.height()),
                            score,
                        })
                    })
                    .collect()
            })
            .collect())
    }
    pub fn detect(
        &mut self,
        imgs: &[RgbImage],
        o: &Options,
        conf: f64,
    ) -> Result<Vec<Vec<Detection>>> {
        let mut results = self.raw(imgs, o, conf)?;
        for (found, img) in results.iter_mut().zip(imgs) {
            let (w, h) = img.dimensions();
            let size = o.tile_size;
            let tiled = size > 0 && size < w.max(h);
            if tiled {
                let step =
                    ((size as f64 * (1. - o.tile_overlap.clamp(0., 0.9))).round() as usize).max(1);
                let starts = |n: u32| {
                    let last = n.saturating_sub(size);
                    (0..last).step_by(step).chain([last])
                };
                for y in starts(h) {
                    for x in starts(w) {
                        let crop = crop_imm(img, x, y, size.min(w), size.min(h)).to_image();
                        for mut d in self.raw(&[crop], o, conf)?.pop().unwrap() {
                            d.rect.x1 += x as f64;
                            d.rect.x2 += x as f64;
                            d.rect.y1 += y as f64;
                            d.rect.y2 += y as f64;
                            found.push(d);
                        }
                    }
                }
            }
            let threshold = if tiled { o.tile_nms_iou } else { o.dedup_iou };
            found.sort_by(|a, b| b.score.total_cmp(&a.score));
            for d in std::mem::take(found) {
                if !found
                    .iter()
                    .any(|e| e.label == d.label && e.rect.iou(d.rect) > threshold)
                {
                    found.push(d);
                }
            }
        }
        Ok(results)
    }
    pub fn region(&mut self, img: RgbImage, o: &Options, roi: Rect) -> Result<Vec<Detection>> {
        let mut results = self
            .detect(std::slice::from_ref(&img), o, o.conf)?
            .pop()
            .unwrap();
        results.retain(|d| roi.contains(d.rect.center()));
        if results.is_empty() && self.device != "cpu" {
            self.device = "cpu".into();
            results = self.detect(&[img], o, o.conf)?.pop().unwrap();
            results.retain(|d| roi.contains(d.rect.center()));
        }
        Ok(results)
    }
    pub fn mask(name: &str, device: &str) -> Result<Self> {
        Self::new(
            MASKS
                .iter()
                .find(|m| m.0 == name)
                .context("Неизвестная модель SAM")?
                .1,
            device,
            true,
        )
    }
    pub fn refine(&mut self, img: &RgbImage, rect: Rect) -> Result<Option<Rect>> {
        let pad = rect.width().max(rect.height()).ceil().max(32.) as u32;
        let x = (rect.x1 as u32).saturating_sub(pad);
        let y = (rect.y1 as u32).saturating_sub(pad);
        let w = img.width().min(rect.x2.ceil() as u32 + pad) - x;
        let h = img.height().min(rect.y2.ceil() as u32 + pad) - y;
        let crop = crop_imm(img, x, y, w, h).to_image();
        let (x, y) = (x as f64, y as f64);
        let reply=self.request(json!({"op":"mask","device":self.device,"bboxes":[[rect.x1-x,rect.y1-y,rect.x2-x,rect.y2-y]]}),&[crop])?;
        if reply.is_null() {
            return Ok(None);
        }
        let components: Vec<[u32; 6]> = serde_json::from_value(reply)?;
        Ok(components
            .into_iter()
            .filter_map(|[l, t, w, h, area, overlap]| {
                let r = Rect {
                    x1: x + l as f64,
                    y1: y + t as f64,
                    x2: x + (l + w) as f64,
                    y2: y + (t + h) as f64,
                };
                (w >= 2 && h >= 2 && area >= 4 && overlap > 0 && r.iou(rect) >= 0.15)
                    .then_some((overlap, r))
            })
            .max_by_key(|c| c.0)
            .map(|c| c.1))
    }
}
