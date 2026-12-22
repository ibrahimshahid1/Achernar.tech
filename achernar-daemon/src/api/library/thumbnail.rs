//! Bounded display images from immutable, catalogued capture assets.

use std::{
    fs::OpenOptions,
    io::{Cursor, Read},
    path::{Component, Path},
};

use image::{
    codecs::jpeg::JpegEncoder, io::Reader, ColorType, DynamicImage, GrayImage, ImageFormat,
    RgbImage,
};
use sha2::{Digest, Sha256};

use crate::{fits, storage::library_repo::ThumbnailSource};

const MAX_SOURCE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_SOURCE_AXIS: u32 = 8192;
const MAX_SOURCE_PIXELS: u64 = 32 * 1024 * 1024;
const MAX_FITS_HEADER: usize = 64 * 1024;
const THUMBNAIL_EDGE: u32 = 640;

pub(super) fn render(root: &Path, sources: &[ThumbnailSource]) -> Option<Vec<u8>> {
    let root = root.canonicalize().ok()?;
    sources.iter().find_map(|source| {
        let bytes = archived_bytes(&root, source)?;
        let image = match source.media_type.as_str() {
            "image/jpeg" => compressed_image(&bytes, ImageFormat::Jpeg),
            "image/png" => compressed_image(&bytes, ImageFormat::Png),
            "application/fits" => fits_image(&bytes),
            _ => None,
        }?;
        let rgb = image.to_rgb8();
        let mut result = Vec::new();
        JpegEncoder::new_with_quality(&mut result, 82)
            .encode(rgb.as_raw(), rgb.width(), rgb.height(), ColorType::Rgb8)
            .ok()?;
        Some(result)
    })
}

fn archived_bytes(root: &Path, source: &ThumbnailSource) -> Option<Vec<u8>> {
    let expected = u64::try_from(source.byte_length).ok()?;
    if !(1..=MAX_SOURCE_BYTES).contains(&expected) {
        return None;
    }
    let relative = Path::new(&source.relative_path);
    if relative.as_os_str().is_empty()
        || !relative
            .components()
            .all(|component| matches!(component, Component::Normal(_)))
    {
        return None;
    }
    let path = root.join(relative).canonicalize().ok()?;
    if !path.starts_with(root) || !path.is_file() {
        return None;
    }

    let mut options = OpenOptions::new();
    options.read(true);
    // Do not follow a replaced leaf symlink or block on a FIFO that replaced
    // a regular file after the canonical path check.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let file = options.open(path).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || metadata.len() != expected {
        return None;
    }
    let mut bytes = Vec::with_capacity(expected as usize);
    file.take(expected + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 != expected
        || format!("{:x}", Sha256::digest(&bytes)) != source.checksum_sha256
    {
        return None;
    }
    Some(bytes)
}

fn supported_geometry(width: u32, height: u32) -> bool {
    (1..=MAX_SOURCE_AXIS).contains(&width)
        && (1..=MAX_SOURCE_AXIS).contains(&height)
        && u64::from(width) * u64::from(height) <= MAX_SOURCE_PIXELS
}

fn compressed_image(bytes: &[u8], format: ImageFormat) -> Option<DynamicImage> {
    if image::guess_format(bytes).ok() != Some(format) {
        return None;
    }
    let reader = || Reader::with_format(Cursor::new(bytes), format);
    let (width, height) = reader().into_dimensions().ok()?;
    if !supported_geometry(width, height) {
        return None;
    }
    let mut limits = image::io::Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_AXIS);
    limits.max_image_height = Some(MAX_SOURCE_AXIS);
    limits.max_alloc = Some(192 * 1024 * 1024);
    let mut reader = reader();
    reader.limits(limits);
    let image = reader.decode().ok()?;
    Some(if width > THUMBNAIL_EDGE || height > THUMBNAIL_EDGE {
        image.thumbnail(THUMBNAIL_EDGE, THUMBNAIL_EDGE)
    } else {
        image
    })
}

fn fits_image(bytes: &[u8]) -> Option<DynamicImage> {
    // Only the daemon's uncompressed primary sensor formats are eligible.
    // Requesting a thumbnail never invokes a RAW, extension or external decoder.
    let (geometry, offset) =
        fits::primary_image(&bytes[..bytes.len().min(MAX_FITS_HEADER)]).ok()?;
    let (width, height) = (geometry.width, geometry.height);
    if !supported_geometry(width, height) {
        return None;
    }
    let plane_size = width as usize * height as usize;
    let bytes_per_pixel = match (geometry.planes, geometry.bitpix) {
        (1, 8) => 1,
        (1, 16) => 2,
        (3, 8) => 3,
        _ => return None,
    };
    let data = bytes.get(offset..offset + plane_size * bytes_per_pixel)?;

    // Sample the primary data to thumbnail geometry directly. Uncompressed
    // source planes never require a second full-size allocation.
    let edge = width.max(height).max(THUMBNAIL_EDGE);
    let output_width = (width * THUMBNAIL_EDGE / edge).max(1);
    let output_height = (height * THUMBNAIL_EDGE / edge).max(1);
    let positions = (0..output_height).flat_map(|y| {
        (0..output_width).map(move |x| {
            let source_x = (2 * x + 1) * width / (2 * output_width);
            let source_y = (2 * y + 1) * height / (2 * output_height);
            (source_y * width + source_x) as usize
        })
    });
    match (geometry.planes, geometry.bitpix) {
        (3, 8) => {
            let rgb = positions
                .flat_map(|i| [data[i], data[plane_size + i], data[2 * plane_size + i]])
                .collect();
            RgbImage::from_raw(output_width, output_height, rgb).map(DynamicImage::ImageRgb8)
        }
        (1, 16) => {
            // FITS BITPIX=16 is signed big-endian. This writer records
            // BZERO=32768 and BSCALE=1 for unsigned sensor samples.
            let mono: Vec<_> = positions
                .map(|i| (i16::from_be_bytes([data[i * 2], data[i * 2 + 1]]) as i32 + 32768) as u16)
                .collect();
            GrayImage::from_raw(output_width, output_height, stretch(&mono))
                .map(DynamicImage::ImageLuma8)
        }
        _ => {
            let mono = positions.map(|i| data[i]).collect();
            GrayImage::from_raw(output_width, output_height, mono).map(DynamicImage::ImageLuma8)
        }
    }
}

/// Reflect the display range of a 16-bit thumbnail so faint scenes are still
/// inspectable. This display transfer is separate from the archived pixels.
fn stretch(samples: &[u16]) -> Vec<u8> {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let last = sorted.len() - 1;
    let black = sorted[last / 100];
    let white = sorted[last - last / 400];
    if white == black {
        return samples.iter().map(|sample| (sample >> 8) as u8).collect();
    }
    samples
        .iter()
        .map(|sample| {
            (u32::from(sample.clamp(&black, &white) - black) * 255 / u32::from(white - black)) as u8
        })
        .collect()
}
