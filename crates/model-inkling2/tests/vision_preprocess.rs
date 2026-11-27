//! Preprocessing against the reference processor: every fixture image decodes to Pillow's RGB
//! bytes, and the tower images to the reference's F32 pixels, bit for bit.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use model_inkling2::vision::{
    Format, ImageError, Rgb, decode, image_tokens, load, preprocess, sniff,
};
use safetensors_mmap::{Dtype, Shard};

struct Fx {
    meta: serde_json::Value,
    trace: BTreeMap<String, (Vec<u64>, Vec<u8>)>,
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inkling2/vision")
}

fn fx() -> &'static Fx {
    static FX: OnceLock<Fx> = OnceLock::new();
    FX.get_or_init(|| {
        let meta =
            serde_json::from_slice(&std::fs::read(dir().join("vision.json")).unwrap()).unwrap();
        let shard = Shard::open(&dir().join("vision_trace.safetensors")).unwrap();
        let trace = shard
            .tensors()
            .iter()
            .filter(|t| t.name.starts_with("img."))
            .map(|t| (t.name.clone(), (t.shape.clone(), shard.bytes(t).to_vec())))
            .collect();
        Fx { meta, trace }
    })
}

fn images() -> Vec<(String, PathBuf, serde_json::Value)> {
    fx().meta["images"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                dir().join(v["file"].as_str().unwrap()),
                v.clone(),
            )
        })
        .collect()
}

#[test]
fn every_image_decodes_to_pillows_rgb() {
    let mut by_format: BTreeMap<String, usize> = BTreeMap::new();
    let mut failed = Vec::new();
    for (name, path, info) in images() {
        let bytes = std::fs::read(&path).unwrap();
        let (shape, want) = &fx().trace[&format!("img.{name}.rgb")];
        let got = match decode(&bytes) {
            Ok(r) => r,
            Err(e) => {
                failed.push(format!("{name}: {e}"));
                continue;
            }
        };
        assert_eq!(
            [u64::from(got.height), u64::from(got.width), 3],
            shape.as_slice(),
            "{name}"
        );
        if &got.data != want {
            let n = got.data.iter().zip(want).filter(|(a, b)| a != b).count();
            let m = got
                .data
                .iter()
                .zip(want)
                .map(|(a, b)| (i32::from(*a) - i32::from(*b)).abs())
                .max()
                .unwrap();
            failed.push(format!(
                "{name}: {n} of {} bytes differ, by up to {m}",
                want.len()
            ));
        }
        assert_eq!(
            u64::from(image_tokens(got.height, got.width)),
            info["tokens"].as_u64().unwrap(),
            "{name}"
        );
        *by_format
            .entry(format!("{:?}", sniff(&bytes).unwrap()))
            .or_default() += 1;
    }
    assert!(
        failed.is_empty(),
        "{} images differ:\n{}",
        failed.len(),
        failed.join("\n")
    );
    // Each format is covered.
    for f in ["Png", "Jpeg", "Webp"] {
        assert!(
            by_format.get(f).copied().unwrap_or(0) >= 10,
            "{by_format:?}"
        );
    }
}

#[test]
fn tower_pixels_are_byte_equal() {
    let towers = fx().meta["tower_images"].as_object().unwrap();
    assert_eq!(towers.len(), 5);
    for img in towers.values() {
        let name = img.as_str().unwrap();
        let bytes = std::fs::read(dir().join(format!("images/{name}.png"))).unwrap();
        let px = load(&bytes).unwrap();
        let (shape, want) = &fx().trace[&format!("img.{name}.pixels")];
        let (ph, pw) = px.padded();
        assert_eq!(
            [3, u64::from(ph), u64::from(pw)],
            shape.as_slice(),
            "{name}"
        );
        let got: Vec<u8> = px.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(&got == want, "{name}: pixels differ");
        assert_eq!(px.tokens(), px.rows * px.cols);
    }
}

#[test]
fn normalisation_of_every_byte_value() {
    // A 1 x 256 strip holding every value and the padding: the reference's constants, one value at a time.
    let rgb = Rgb {
        height: 1,
        width: 256,
        data: (0..=255u8).flat_map(|v| [v, v, v]).collect(),
    };
    let px = preprocess(&rgb);
    let inv = (1.0f64 / 255.0) as f32;
    for v in 0..256usize {
        assert_eq!(
            px.data[v].to_bits(),
            ((v as f32 * inv - 0.5) / 0.5).to_bits()
        );
    }
    // -1 times 1/255 is exactly -(1/255).
    assert_eq!(
        px.data[300].to_bits(),
        ((-inv - 0.5) / 0.5).to_bits(),
        "padding"
    );
    assert_eq!((px.rows, px.cols), (1, 7));
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(dir().join("images").join(name)).unwrap()
}

/// Rewrites the first byte pair `from` of a JPEG's header into `to`.
fn patch_marker(mut b: Vec<u8>, from: [u8; 2], to: [u8; 2]) -> Vec<u8> {
    let i = b
        .windows(2)
        .position(|w| w == from)
        .expect("marker present");
    b[i..i + 2].copy_from_slice(&to);
    b
}

fn sof_offset(b: &[u8]) -> usize {
    b.windows(2).position(|w| w == [0xFF, 0xC0]).unwrap()
}

#[test]
fn refusals_by_name() {
    assert_eq!(decode(b"BM\0\0\0\0"), Err(ImageError::UnknownFormat));
    assert_eq!(decode(&[]), Err(ImageError::UnknownFormat));

    // Sizes: PNG headers of 4097 x 1 and 1 x 0 (the decoder stops at the header).
    let png = fixture("png_rgb_1x1.png");
    for (w, h) in [(4097u32, 1u32), (1, 4097), (1, 0)] {
        let mut b = png.clone();
        b[16..20].copy_from_slice(&w.to_be_bytes());
        b[20..24].copy_from_slice(&h.to_be_bytes());
        let crc = crc32(&b[12..29]);
        b[29..33].copy_from_slice(&crc.to_be_bytes());
        let e = decode(&b).unwrap_err();
        assert!(
            matches!(e, ImageError::Size { .. }) || matches!(e, ImageError::Decode { .. }),
            "{w}x{h}: {e}"
        );
        if h != 0 {
            assert_eq!(
                e,
                ImageError::Size {
                    height: h,
                    width: w
                }
            );
        }
    }
    // JPEG size from the frame header.
    let jpg = fixture("jpeg_420_41x79.jpeg");
    let mut b = jpg.clone();
    let s = sof_offset(&b);
    b[s + 5..s + 7].copy_from_slice(&5000u16.to_be_bytes());
    assert_eq!(
        decode(&b),
        Err(ImageError::Size {
            height: 5000,
            width: 79
        })
    );
    // JPEG kinds.
    let un = |b: &[u8]| match decode(b) {
        Err(ImageError::Unsupported { format, what }) => {
            assert_eq!(format, Format::Jpeg);
            what
        }
        other => panic!("{other:?}"),
    };
    assert_eq!(
        un(&patch_marker(jpg.clone(), [0xFF, 0xC0], [0xFF, 0xC3])),
        "lossless JPEG"
    );
    assert_eq!(
        un(&patch_marker(jpg.clone(), [0xFF, 0xC0], [0xFF, 0xC9])),
        "arithmetic-coded JPEG"
    );
    assert_eq!(
        un(&patch_marker(jpg.clone(), [0xFF, 0xC0], [0xFF, 0xC5])),
        "hierarchical JPEG"
    );
    let mut b = jpg.clone();
    b[s + 4] = 12;
    assert_eq!(un(&b), "12-bit samples");
    // 4:4:0 (luma 1x2, chroma 1x1).
    let mut b = jpg.clone();
    b[s + 11] = 0x12;
    assert_eq!(un(&b), "chroma sampling 1x2,1x1,1x1");
    // APNG: an acTL chunk before IDAT.
    let mut b = png.clone();
    let actl = chunk(b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]);
    b.splice(33..33, actl);
    assert_eq!(
        decode(&b),
        Err(ImageError::Unsupported {
            format: Format::Png,
            what: "animated PNG (APNG)".into()
        })
    );
    // Truncated data is an error, never a picture.
    let w = fixture("webp_lossy_41x79.webp");
    assert!(matches!(
        decode(&w[..w.len() / 2]),
        Err(ImageError::Decode {
            format: Format::Webp,
            ..
        })
    ));
    assert!(matches!(
        decode(&jpg[..40]),
        Err(ImageError::Decode {
            format: Format::Jpeg,
            ..
        })
    ));
    assert!(matches!(
        decode(&png[..40]),
        Err(ImageError::Decode {
            format: Format::Png,
            ..
        })
    ));
}

fn chunk(tag: &[u8], data: &[u8]) -> Vec<u8> {
    let mut v = (data.len() as u32).to_be_bytes().to_vec();
    v.extend_from_slice(tag);
    v.extend_from_slice(data);
    let crc = crc32(&v[4..]);
    v.extend_from_slice(&crc.to_be_bytes());
    v
}

fn crc32(d: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in d {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

#[test]
fn rgb_trace_dtype_is_u8() {
    let shard = Shard::open(&dir().join("vision_trace.safetensors")).unwrap();
    let t = shard
        .tensors()
        .iter()
        .find(|t| t.name.ends_with(".rgb"))
        .unwrap();
    assert_eq!(t.dtype, Some(Dtype::U8));
}
