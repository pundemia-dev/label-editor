use anyhow::{Result, ensure};
use clap::Parser;
use label_editor::{batch::Batch, media};
use std::{collections::HashSet, path::PathBuf};

#[derive(Parser)]
#[command(version, about = "Автоматическая разметка фото и видео с помощью YOLO")]
struct Args {
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    #[arg(short, long)]
    out: Option<PathBuf>,
    #[arg(long)]
    recursive: bool,
    #[command(flatten)]
    batch: Batch,
}
fn main() -> Result<()> {
    let args = Args::parse();
    let mut files = vec![];
    let mut images = vec![];
    let mut jobs = vec![];
    for input in &args.inputs {
        let p = input.canonicalize()?;
        if p.is_dir() {
            files.extend(media::scan(&p, args.recursive)?);
        } else {
            files.push(p);
        }
    }
    files.sort();
    files.dedup();
    for p in files {
        match media::kind(&p) {
            Some(true) => jobs.push(media::open(&p)?),
            Some(false) => images.push(p),
            None => {}
        }
    }
    if !images.is_empty() {
        let path = if args.inputs.len() == 1 && args.inputs[0].is_dir() {
            args.inputs[0].canonicalize()?
        } else if images.len() == 1 {
            images[0].clone()
        } else {
            PathBuf::from("images")
        };
        jobs.push(media::images(path, images)?);
    }
    ensure!(!jobs.is_empty(), "Нет материала");
    let nested = jobs.len() > 1;
    let mut used = HashSet::new();
    for m in jobs {
        let mut out = args.out.clone().unwrap_or_else(|| {
            if nested {
                "autolabel_out".into()
            } else if m.path == std::path::Path::new("images") {
                "autolabel_images".into()
            } else {
                m.output()
            }
        });
        if nested {
            let mut name = m.name();
            let mut n = 2;
            while !used.insert(name.clone()) {
                name = format!("{}_{n}", m.name());
                n += 1;
            }
            out.push(name);
        }
        let result = args.batch.run(&m, &out, |i, total| {
            eprint!("\r{}: {i}/{total}", m.name());
            Ok(())
        })?;
        println!("\n{}: {} объектов", out.display(), result.tracks.len());
    }
    Ok(())
}
