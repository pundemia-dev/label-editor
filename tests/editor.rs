use anyhow::Result;
use label_editor::{formats::*, model::*};
use std::fs;

fn rect(x: f64) -> Rect {
    Rect::between((x, 0.), (x + 10., 10.))
}
#[test]
fn round_trip() -> Result<()> {
    for video in [true, false] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(if video {
            "тест.mp4"
        } else {
            "тест.jpg"
        });
        let images = if video {
            vec![]
        } else {
            vec![ImageInfo {
                path: path.clone(),
                name: "тест.jpg".into(),
                stem: "тест".into(),
                width: 100,
                height: 100,
            }]
        };
        let m = Media {
            path,
            video,
            width: 100,
            height: 100,
            frames: if video { 5 } else { 1 },
            fps: 25.,
            images,
        };
        let mut d = Annotations::default();
        d.ensure_class("bird");
        d.put(0, 0, "A & B", Annotation::manual(rect(5.)));
        if video {
            d.put(0, 4, "A & B", Annotation::manual(rect(10.)));
        }
        save(&m.output(), &m, &d, &Export::default())?;
        assert_eq!(load(&discover(&m).unwrap(), &m)?, d);
        assert_eq!(load(&m.output().join("annotations/тест.xml"), &m)?, d);
        let txt = m.output().join(if video {
            "labels/000000.txt"
        } else {
            "labels/тест.txt"
        });
        assert_eq!(
            fs::read_to_string(txt)?,
            "1 0.100000 0.050000 0.100000 0.100000\n"
        );
    }
    Ok(())
}
#[test]
fn merge_and_interpolate() {
    let mut d = Annotations::default();
    for f in [0, 2, 4] {
        d.put(3, f, "a", Annotation::manual(rect(f as f64)));
    }
    d.put(8, 2, "b", Annotation::manual(rect(5.)));
    d.tracks.get_mut(&3).unwrap().fill_gaps();
    d.reassign(3, 8, 2, true);
    assert_eq!(d.tracks[&3].boxes.len(), 2);
    assert_eq!(d.tracks[&8].boxes.len(), 3);
    assert_eq!(d.tracks[&8].boxes[&3].rect, rect(3.));
    assert_eq!(d.tracks[&8].label, "b");
}
#[test]
fn region_respects_selection_and_mode() {
    let mut d = Annotations::default();
    for i in [3, 4] {
        d.put(i, 0, "a", Annotation::manual(rect(1.)));
    }
    let new = Detection {
        label: "b".into(),
        score: 0.9,
        rect: rect(2.),
    };
    d.detect(0, rect(1.), vec![new.clone()], Target::Into, true, Some(3));
    assert_eq!(d.tracks.len(), 1);
    assert_eq!(d.tracks[&3].label, "b");
    d.detect(0, rect(1.), vec![new], Target::New, true, None);
    assert!(d.tracks.contains_key(&4));
}

#[test]
fn legacy_track_metadata_and_sparse_frames() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tracks.json");
    fs::write(
        &path,
        r#"{
      "task":"video", "classes":["bird","чайка"], "tracks":[{"id":42,"cls":1}],
      "frame_boxes":{"1":[{"track_id":42,"x1":-5,"y1":1,"x2":30,"y2":12,"score":0.75}],"5":[]}
    }"#,
    )?;
    let m = Media {
        path: dir.path().join("clip.mp4"),
        video: true,
        width: 20,
        height: 30,
        fps: 30.,
        frames: 3,
        images: vec![],
    };
    let data = load(&path, &m)?;
    assert_eq!(data.tracks[&42].label, "чайка");
    let a = data.tracks[&42].boxes[&1];
    assert_eq!(a.score, 0.75);
    assert_eq!(a.rect.width(), 20.);
    Ok(())
}

#[test]
#[ignore = "Требуются python3, NumPy и FFmpeg; модели заменены тестовым детектором"]
fn cli_video_with_test_detector() -> Result<()> {
    use std::process::Command;
    let dir = tempfile::tempdir()?;
    let video = dir.path().join("clip.mp4");
    assert!(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=blue:size=128x96:rate=10:duration=1",
                "-c:v",
                "mpeg4"
            ])
            .arg(&video)
            .status()?
            .success()
    );
    fs::write(
        dir.path().join("torch.py"),
        "from types import SimpleNamespace as NS\ncuda=NS(is_available=lambda:False)\nbackends=NS(mps=cuda)\n",
    )?;
    fs::write(
        dir.path().join("ultralytics.py"),
        r#"
from types import SimpleNamespace as NS
SAM=None
class YOLO:
    names={14:'bird'}
    def __init__(self, path): pass
    def predict(self, images, **kwargs):
        assert kwargs['classes']==[14] and images[0].shape==(96,128,3)
        assert images[0][0,0,0]>200
        data=NS(tolist=lambda:[[10,10,20,20,0.8,14]])
        return [NS(boxes=NS(data=NS(detach=lambda:NS(cpu=lambda:data)))) for _ in images]
"#,
    )?;
    let status = Command::new(env!("CARGO_BIN_EXE_label-autolabel"))
        .env("LABEL_EDITOR_PYTHON", "python3")
        .env("PYTHONPATH", dir.path())
        .arg(&video)
        .args(["--stride", "2", "--batch-size", "3"])
        .status()?;
    assert!(status.success());
    let m = label_editor::media::open(&video)?;
    let data = load(&discover(&m).unwrap(), &m)?;
    assert_eq!(data.tracks.len(), 1);
    assert_eq!(data.tracks[&0].boxes.len(), 10);
    assert!(data.tracks[&0].boxes[&1].interpolated);
    assert!(m.output().join("preview.mp4").is_file());
    Ok(())
}
