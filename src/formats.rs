use crate::model::*;
use anyhow::{Context, Result, bail, ensure};
use quick_xml::escape::escape;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fmt::Write as _,
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub fn discover(m: &Media) -> Option<PathBuf> {
    let mut roots = vec![m.output()];
    if m.path.is_dir() {
        roots.extend([
            m.path.clone(),
            m.path.with_file_name(format!("{}_autolabel", m.name())),
        ]);
    }
    for root in roots {
        for path in [
            root.join(if m.video {
                "tracks.json"
            } else {
                "detections.json"
            }),
            root.join("annotations").join(format!("{}.xml", m.name())),
        ] {
            if path.is_file() {
                return Some(path);
            }
        }
    }
    if m.video {
        return m
            .path
            .parent()?
            .join("annotations")
            .join(format!("{}.xml", m.name()))
            .canonicalize()
            .ok();
    }
    None
}
pub fn root(path: &Path) -> PathBuf {
    let parent = path.parent().unwrap_or(Path::new("."));
    if parent.ends_with("annotations") {
        parent.parent().unwrap_or(parent)
    } else {
        parent
    }
    .to_owned()
}

fn image_index(m: &Media, source: &str, name: &str, used: &mut HashSet<usize>) -> Option<usize> {
    let path = Path::new(if name.is_empty() { source } else { name });
    let src = Path::new(source).canonicalize().ok();
    let index = m
        .images
        .iter()
        .position(|im| Some(&im.path) == src.as_ref())
        .or_else(|| {
            m.images
                .iter()
                .position(|im| im.name == name || Some(im.name.as_ref()) == path.file_name())
        })
        .or_else(|| {
            m.images
                .iter()
                .position(|im| im.path.file_stem() == path.file_stem())
        })?;
    used.insert(index).then_some(index)
}
pub fn load(path: &Path, m: &Media) -> Result<Annotations> {
    let text = fs::read_to_string(path).with_context(|| path.display().to_string())?;
    if text.trim_start().starts_with('<') {
        read_xml(&text, m)
    } else {
        read_json(serde_json::from_str(&text)?, m)
    }
}
fn read_xml(text: &str, m: &Media) -> Result<Annotations> {
    let doc = roxmltree::Document::parse(text)?;
    let root = doc.root_element();
    ensure!(root.has_tag_name("annotations"), "Ожидался CVAT XML");
    let mut data = Annotations::default();
    let mut used = HashSet::new();
    for n in root.descendants().filter(|n| n.has_tag_name("label")) {
        if let Some(name) = n
            .children()
            .find(|e| e.has_tag_name("name"))
            .and_then(|e| e.text())
        {
            data.ensure_class(name);
        }
    }
    for node in root
        .children()
        .filter(|e| e.has_tag_name("track") || e.has_tag_name("image"))
    {
        ensure!(
            m.video == node.has_tag_name("track"),
            "Тип разметки не совпадает с материалом"
        );
        let frame = if m.video {
            0
        } else if let Some(i) = image_index(m, "", node.attribute("name").unwrap_or(""), &mut used)
        {
            i
        } else {
            continue;
        };
        for b in node
            .children()
            .filter(|e| e.has_tag_name("box") && e.attribute("outside") != Some("1"))
        {
            let num = |key: &str| -> Result<f64> {
                let v: f64 = b.attribute(key).context("Нет координаты CVAT")?.parse()?;
                ensure!(v.is_finite(), "Некорректная координата");
                Ok(v)
            };
            let rect = Rect {
                x1: num("xtl")?,
                y1: num("ytl")?,
                x2: num("xbr")?,
                y2: num("ybr")?,
            };
            let (id, frame, label) = if m.video {
                (
                    node.attribute("id").context("Нет id")?.parse()?,
                    b.attribute("frame").context("Нет frame")?.parse()?,
                    node.attribute("label"),
                )
            } else {
                (data.next_id(), frame, b.attribute("label"))
            };
            if frame < m.frames && rect.width() > 0. && rect.height() > 0. {
                let (w, h) = m.size(frame);
                data.put(
                    id,
                    frame,
                    label.unwrap_or("bird"),
                    Annotation::manual(rect.clipped(w, h)),
                );
            }
        }
    }
    ensure!(
        m.video || !used.is_empty(),
        "Изображения из разметки не найдены"
    );
    Ok(data)
}
fn read_json(v: Value, m: &Media) -> Result<Annotations> {
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let mut data = Annotations::default();
    for c in list(&v["classes"]) {
        if let Some(c) = c.as_str() {
            data.ensure_class(c);
        }
    }
    let mut labels = BTreeMap::new();
    for t in list(&v["tracks"]) {
        if let Some(id) = t["id"].as_u64() {
            let name = t["label"]
                .as_str()
                .map(String::from)
                .or_else(|| data.classes.get(t["cls"].as_u64()? as usize).cloned());
            if let Some(n) = name {
                labels.insert(id, n);
            }
        }
    }
    let mut add = |frame: usize, boxes: &Value| -> Result<()> {
        if frame >= m.frames {
            return Ok(());
        }
        let (w, h) = m.size(frame);
        for b in boxes.as_array().context("Ожидался массив боксов")? {
            let id = if m.video {
                b["track_id"].as_u64().context("Нет track_id")?
            } else {
                data.next_id()
            };
            let label = b["label"]
                .as_str()
                .filter(|v| !v.is_empty())
                .or_else(|| labels.get(&id).map(String::as_str))
                .unwrap_or("bird");
            let coord = |k: &str| b[k].as_f64().context("Нет координаты JSON");
            let rect = Rect {
                x1: coord("x1")?,
                y1: coord("y1")?,
                x2: coord("x2")?,
                y2: coord("y2")?,
            };
            if rect.width() > 0. && rect.height() > 0. {
                data.put(
                    id,
                    frame,
                    label,
                    Annotation {
                        rect: rect.clipped(w, h),
                        score: b["conf"].as_f64().or(b["score"].as_f64()).unwrap_or(1.),
                        interpolated: b["interpolated"].as_bool().unwrap_or(false),
                    },
                );
            }
        }
        Ok(())
    };
    if m.video {
        match &v["frame_boxes"] {
            Value::Array(frames) => {
                for entry in frames {
                    add(
                        entry["frame"].as_u64().context("Нет frame")? as usize,
                        &entry["boxes"],
                    )?;
                }
            }
            Value::Object(frames) => {
                for (frame, boxes) in frames {
                    add(frame.parse()?, boxes)?;
                }
            }
            _ => bail!("Ожидалась видеоразметка frame_boxes"),
        }
    } else {
        let mut used = HashSet::new();
        for entry in v["images"]
            .as_array()
            .context("Ожидалась разметка изображений")?
        {
            if let Some(i) = image_index(
                m,
                entry["source"].as_str().unwrap_or(""),
                entry["name"].as_str().unwrap_or(""),
                &mut used,
            ) {
                add(i, &entry["detections"])?;
            }
        }
        ensure!(!used.is_empty(), "Изображения из разметки не найдены");
    }
    Ok(data)
}

#[derive(Default, Clone, Debug, clap::Args)]
pub struct Export {
    #[arg(long)]
    pub no_json: bool,
    #[arg(long)]
    pub no_yolo: bool,
    #[arg(long)]
    pub no_csv: bool,
    #[arg(long)]
    pub no_cvat: bool,
}

fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    file.write_all(bytes)?;
    file.persist(path)?;
    Ok(())
}
fn xml_box(x: &mut String, attrs: &str, r: Rect) {
    writeln!(x,r#"    <box {attrs} xtl="{:.2}" ytl="{:.2}" xbr="{:.2}" ybr="{:.2}" occluded="0" z_order="0"/>"#,r.x1,r.y1,r.x2,r.y2).unwrap();
}
pub fn save(out: &Path, m: &Media, data: &Annotations, opt: &Export) -> Result<()> {
    fs::create_dir_all(out)?;
    if !opt.no_yolo {
        fs::create_dir_all(out.join("labels"))?;
    }
    let mut classes = data.classes.clone();
    for t in data.tracks.values() {
        if !classes.contains(&t.label) {
            classes.push(t.label.clone());
        }
    }
    let index = |label: &str| classes.iter().position(|c| c == label).unwrap();
    let name = m.name();
    let filename = m
        .path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let base = if m.video { "tracks" } else { "detections" };
    let mode = if m.video {
        "interpolation"
    } else {
        "annotation"
    };
    let mut xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<annotations><version>1.1</version><meta><task><id>0</id><name>{}</name><size>{}</size><mode>{mode}</mode><overlap>0</overlap><labels>",
        escape(&name),
        m.frames
    );
    for c in &classes {
        write!(
            xml,
            "<label><name>{}</name><type>rectangle</type><attributes/></label>",
            escape(c)
        )?;
    }
    xml.push_str("</labels>");
    if m.video {
        write!(
            xml,
            "<original_size><width>{}</width><height>{}</height></original_size><source>{}</source><start_frame>0</start_frame><stop_frame>{}</stop_frame>",
            m.width,
            m.height,
            escape(&filename),
            m.frames - 1
        )?;
    }
    xml.push_str("</task></meta>\n");
    let mut frames = vec![vec![]; m.frames];
    let mut tracks = vec![];
    for (&id, t) in &data.tracks {
        if t.boxes.is_empty() {
            continue;
        }
        if m.video {
            let hits = t.boxes.values().filter(|a| !a.interpolated).count();
            let mean = t.boxes.values().map(|a| a.score).sum::<f64>() / t.boxes.len() as f64;
            tracks.push(json!({"id":id,"label":t.label,"cls":index(&t.label),"start_frame":t.boxes.keys().next(),"end_frame":t.boxes.keys().next_back(),"frames":t.boxes.len(),"hits":hits,"mean_conf":mean}));
            writeln!(
                xml,
                "  <track id=\"{id}\" label=\"{}\" source=\"auto\">",
                escape(&t.label)
            )?;
        }
        for (&f, &a) in &t.boxes {
            ensure!(f < m.frames, "Кадр {f} вне материала");
            let (w, h) = m.size(f);
            let r = a.rect.clipped(w, h);
            frames[f].push((id, &t.label, Annotation { rect: r, ..a }));
            if m.video && !opt.no_cvat {
                xml_box(
                    &mut xml,
                    &format!("frame=\"{f}\" keyframe=\"1\" outside=\"0\""),
                    r,
                );
                if f + 1 < m.frames && !t.boxes.contains_key(&(f + 1)) {
                    xml_box(
                        &mut xml,
                        &format!("frame=\"{}\" keyframe=\"1\" outside=\"1\"", f + 1),
                        r,
                    );
                }
            }
        }
        if m.video {
            xml.push_str("  </track>\n");
        }
    }
    let mut csv = csv::Writer::from_writer(Vec::new());
    if m.video {
        csv.write_record([
            "frame",
            "track_id",
            "label",
            "x1",
            "y1",
            "x2",
            "y2",
            "conf",
            "interpolated",
        ])?;
    } else {
        csv.write_record(["image", "label", "x1", "y1", "x2", "y2", "conf"])?;
    }
    let count: usize = frames.iter().map(Vec::len).sum();
    let nonempty = frames.iter().filter(|v| !v.is_empty()).count();
    let mut records = vec![];
    for (f, items) in frames.into_iter().enumerate() {
        let (w, h) = m.size(f);
        let mut yolo = String::new();
        let mut boxes = vec![];
        let (stem, file) = if m.video {
            (format!("{f:06}"), f.to_string())
        } else {
            let im = &m.images[f];
            writeln!(
                xml,
                "  <image id=\"{f}\" name=\"{}\" width=\"{w}\" height=\"{h}\">",
                escape(&im.name)
            )?;
            (im.stem.clone(), im.name.clone())
        };
        for (id, label, a) in items {
            let r = a.rect;
            let (x, y) = r.center();
            if !opt.no_yolo {
                writeln!(
                    yolo,
                    "{} {:.6} {:.6} {:.6} {:.6}",
                    index(label),
                    x / w as f64,
                    y / h as f64,
                    r.width() / w as f64,
                    r.height() / h as f64
                )?;
            }
            if !opt.no_csv {
                let mut row = vec![file.clone()];
                if m.video {
                    row.push(id.to_string());
                }
                row.push(label.clone());
                row.extend([r.x1, r.y1, r.x2, r.y2].map(|n| format!("{n:.2}")));
                row.push(format!("{:.4}", a.score));
                if m.video {
                    row.push(u8::from(a.interpolated).to_string());
                }
                csv.write_record(row)?;
            }
            if !opt.no_json {
                let mut b =
                    json!({"label":label,"x1":r.x1,"x2":r.x2,"y1":r.y1,"y2":r.y2,"conf":a.score});
                if m.video {
                    b["track_id"] = id.into();
                    b["interpolated"] = a.interpolated.into();
                }
                boxes.push(b);
            }
            if !m.video && !opt.no_cvat {
                xml_box(&mut xml, &format!("label=\"{}\"", escape(label)), r);
            }
        }
        if !opt.no_yolo {
            atomic(
                &out.join("labels").join(format!("{stem}.txt")),
                yolo.as_bytes(),
            )?;
        }
        if !m.video {
            xml.push_str("  </image>\n");
        }
        if !opt.no_json {
            records.push(if m.video{json!({"frame":f,"boxes":boxes})}else{json!({"name":file,"source":m.images[f].path,"width":w,"height":h,"detections":boxes})});
        }
    }
    if !opt.no_cvat {
        xml.push_str("</annotations>\n");
        fs::create_dir_all(out.join("annotations"))?;
        atomic(
            &out.join("annotations").join(format!("{name}.xml")),
            xml.as_bytes(),
        )?;
    }
    if !opt.no_csv {
        atomic(&out.join(format!("{base}.csv")), &csv.into_inner()?)?;
    }
    atomic(
        &out.join("classes.txt"),
        classes
            .iter()
            .map(|name| format!("{name}\n"))
            .collect::<String>()
            .as_bytes(),
    )?;
    if !opt.no_json {
        let mut summary = if m.video {
            json!({"boxes":count,"tracks":tracks.len(),"frames_with_boxes":nonempty})
        } else {
            json!({"boxes":count,"images":m.frames,"images_with_boxes":nonempty})
        };
        let mut doc = if m.video {
            json!({"task":"video","source":m.path,"name":filename,"width":m.width,"height":m.height,"fps":m.fps,"frames":m.frames,"tracks":tracks})
        } else {
            json!({"task":"images","name":name})
        };
        doc["summary"] = summary.clone();
        doc["classes"] = json!(classes);
        doc[if m.video { "frame_boxes" } else { "images" }] = Value::Array(records);
        summary["out"] = json!(out);
        summary["type"] = doc["task"].clone();
        if m.video {
            for k in ["source", "fps", "frames", "width", "height"] {
                summary[k] = doc[k].clone();
            }
        }
        atomic(
            &out.join("summary.json"),
            &serde_json::to_vec_pretty(&summary)?,
        )?;
        atomic(
            &out.join(format!("{base}.json")),
            &serde_json::to_vec_pretty(&doc)?,
        )?;
    }
    Ok(())
}
