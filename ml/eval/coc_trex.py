"""Export private TREx RGB nominal stream0 HDF5 minutes as native RGB PNGs."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ml.data_pipeline.public_common import sha256_file, write_json

ARCHIVE = 'https://data.phys.ucalgary.ca/sort_by_project/TREx/RGB/stream0/'
DOCUMENTATION = 'https://data.phys.ucalgary.ca/data/datasets/trex_rgb.html'
DATA_POLICY = 'https://data.phys.ucalgary.ca/data/data_policy.html'
REFERENCE_LOADER = 'https://github.com/ucalgary-srs/pyUCalgarySRS/blob/main/pyucalgarysrs/data/read/_trex_rgb.py'
REFERENCE_DISPLAY = 'https://github.com/ucalgary-srs/pyUCalgarySRS/blob/main/examples/notebooks/read_trex_rgb.ipynb'
NAME = re.compile(r'(?P<date>\d{8})_(?P<time>\d{4})_(?P<site>[a-z]{4})_(?P<imager>rgb-\d{2})_full\.h5')
FRAME_SHAPE = (480, 553, 3)
CADENCE_SECONDS = 3
SLOTS = 20
# The camera clock jitters within each nominal three-second acquisition slot.
MAX_SLOT_JITTER_SECONDS = 0.75
PILOT = "59f75ac774c7048887e6d7f876e4fc062e98e129882b8c4553f429772804194b"


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("TREx pilot or review asset changed")
    return raw


def nominal_slot(stamp):
    """Within-minute slot from UTC time, independent of the packed HDF5 offset."""
    since = stamp.second + stamp.microsecond / 1e6
    slot = round(since / CADENCE_SECONDS)
    if not 0 <= slot < SLOTS or abs(since - slot*CADENCE_SECONDS) > MAX_SLOT_JITTER_SECONDS:
        raise ValueError("TREx timestamp off nominal cadence")
    return slot


def utc(value: str) -> datetime:
    value = datetime.fromisoformat(value.removesuffix(' UTC') + '+00:00'
                                  if value.endswith(' UTC') else value)
    if value.utcoffset() != timedelta(0):
        raise ValueError('Expected a timestamp with explicit UTC offset')
    return value.astimezone(timezone.utc)


def iso(value: datetime) -> str:
    return value.isoformat(timespec='microseconds').replace('+00:00', 'Z')


@dataclass(frozen=True)
class Minute:
    archive_path: str
    camera: str
    start: datetime
    site: str
    imager: str


def archive_minute(archive_path: str) -> Minute:
    name = archive_path.rsplit('/', 1)[-1]
    match = NAME.fullmatch(name)
    if match is None:
        raise ValueError(f'Expected a nominal stream0 HDF5 filename: {archive_path}')
    start = datetime.strptime(match['date'] + match['time'], '%Y%m%d%H%M').replace(tzinfo=timezone.utc)
    site, imager = match['site'], match['imager']
    camera = f'{site}_{imager}'
    expected = f'{start:%Y/%m/%d}/{camera}/ut{start:%H}/{name}'
    if archive_path != expected:
        raise ValueError(f'Archive directory disagrees with filename: {archive_path}')
    return Minute(archive_path, camera, start, site, imager)


def read_minute(path: Path, minute: Minute):
    import h5py

    with h5py.File(path, 'r') as source:
        fields = source['metadata/file'].attrs
        if (fields['project_unique_id'], fields['site_unique_id'], fields['imager_unique_id']) != (
            'trex', minute.site, minute.imager
        ):
            raise ValueError(f'Embedded camera identity disagrees with filename: {path.name}')
        lat, lon = float(fields['geographic_latitude']), float(fields['geographic_longitude'])
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError(f'Invalid embedded station coordinates: {path.name}')
        identity = dict(latitude=lat, longitude=lon, camera_serial=str(fields['camera_serial']),
                        lens_serial=str(fields['lens_serial']))
        images = source['data/images']
        timestamps = source['data/timestamp']
        if (images.dtype != np.uint8 or images.ndim != 4 or images.shape[:3] != FRAME_SHAPE
                or timestamps.shape != (images.shape[3],) or not 1 <= images.shape[3] <= SLOTS):
            raise ValueError(f'Wrong native RGB shape, type or timestamp count: {path.name}')
        metadata = source['metadata/frame']
        if set(metadata) != {f'frame{i}' for i in range(images.shape[3])}:
            raise ValueError(f'Frame metadata indices differ from image indices: {path.name}')
        records = []
        last_slot = -1
        for index, stamp in enumerate(timestamps.asstr()[:]):
            timestamp = utc(stamp)
            info = metadata[f'frame{index}'].attrs
            end = utc(info['image_effective_end_timestamp'])
            if (timestamp != utc(info['image_request_start_timestamp'])
                    or info['mode_unique_id'] != 'full' or info['shutter_state'] != 'open'
                    or not timedelta(0) < end - timestamp <= timedelta(seconds=3.5)):
                raise ValueError(f'Frame exposure metadata contradicts nominal timestamp: {path.name}[{index}]')
            elapsed = (timestamp - minute.start).total_seconds()
            slot = round(elapsed / CADENCE_SECONDS)
            if (elapsed < 0 or not last_slot < slot < SLOTS
                    or abs(elapsed - slot * CADENCE_SECONDS) > MAX_SLOT_JITTER_SECONDS):
                raise ValueError(f'Frame timestamp is out of minute, duplicated or off nominal cadence: {path.name}[{index}]')
            records.append((timestamp, slot))
            last_slot = slot
        return images[:], identity, records


def export(raw: Path, roster: Path, out: Path) -> dict:
    minutes = [archive_minute(line) for line in roster.read_text().splitlines() if line]
    if not minutes or len(set(minutes)) != len(minutes):
        raise ValueError('Selection must contain unique TREx minute paths')
    if out.exists():
        raise FileExistsError(out)
    rows, sources, gaps = [], [], []
    stations, pixel_hashes, repeats = {}, {}, []
    output_parent = out.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.trex-', dir=output_parent) as scratch:
        stage = Path(scratch) / 'output'
        (stage / 'frames').mkdir(parents=True)
        previous = previous_slot = None
        for minute in sorted(minutes, key=lambda item: (item.camera, item.start)):
            path = raw / minute.archive_path.rsplit('/', 1)[-1]
            images, identity, frames = read_minute(path, minute)
            if stations.setdefault(minute.camera, identity) != identity:
                raise ValueError(f'Camera or location changed for {minute.camera}')
            missing_slots = sorted(set(range(SLOTS)) - {slot for _, slot in frames})
            sources.append(dict(path=path.name, url=ARCHIVE + minute.archive_path, sha256=sha256_file(path),
                                bytes=path.stat().st_size, camera=minute.camera, frames=len(frames),
                                first_utc=iso(frames[0][0]), last_utc=iso(frames[-1][0]),
                                expected_slots=SLOTS, missing_slots=missing_slots))
            for source_index, (timestamp, slot) in enumerate(frames):
                nominal_slot = minute.start + timedelta(seconds=slot * CADENCE_SECONDS)
                frame_id = f'{minute.camera}-{timestamp:%Y%m%dT%H%M%S.%fZ}'
                relpath = f'frames/{frame_id}.png'
                rgb = np.ascontiguousarray(images[..., source_index])
                pixels_sha = sha256(rgb.tobytes()).hexdigest()
                if pixels_sha in pixel_hashes:
                    repeats.append(dict(id=frame_id, identical_pixels_to=pixel_hashes[pixels_sha]))
                pixel_hashes.setdefault(pixels_sha, frame_id)
                contiguous = False
                if previous is not None and previous['camera'] == minute.camera:
                    elapsed = (nominal_slot - previous_slot).total_seconds()
                    contiguous = elapsed == CADENCE_SECONDS
                    if not contiguous:
                        gaps.append(dict(previous=previous['id'], next=frame_id,
                                         seconds=(timestamp - utc(previous['utc'])).total_seconds(),
                                         missing_slots=int(elapsed / CADENCE_SECONDS) - 1))
                Image.fromarray(rgb).save(stage / relpath, compress_level=1)
                with Image.open(stage / relpath) as png:
                    if png.mode != 'RGB' or not np.array_equal(np.asarray(png), rgb):
                        raise ValueError(f'PNG round trip changed native RGB samples: {frame_id}')
                row = dict(id=frame_id, camera=minute.camera, utc=iso(timestamp), path=relpath,
                           sequence=previous['sequence'] if contiguous else frame_id,
                           previous_id=previous['id'] if contiguous else None,
                           png_sha256=sha256_file(stage / relpath), rgb_sha256=pixels_sha,
                           source=path.name, source_index=source_index)
                rows.append(row)
                previous, previous_slot = row, nominal_slot
        provenance = dict(
            dataset='UCalgary Space Remote Sensing TREx RGB nominal stream0',
            doi='10.11575/4p8e-1k65', documentation=DOCUMENTATION, data_policy=DATA_POLICY,
            reference_loader=REFERENCE_LOADER, reference_display=REFERENCE_DISPLAY,
            archive=ARCHIVE, roster_sha256=sha256_file(roster), adapter_sha256=sha256_file(__file__),
            usage='Private evaluation under UCalgary data policy',
            axes='HDF5 [row, column, RGB channel, frame] to PNG [row, column, RGB channel]',
            orientation='Native upper-origin raster. PyUCalgarySRS flips rows for its lower-origin display.',
            georeferenced=False, shape=list(FRAME_SHAPE), dtype='uint8', timestamp='Exposure request start UTC',
            cadence_seconds=CADENCE_SECONDS, max_slot_jitter_seconds=MAX_SLOT_JITTER_SECONDS,
            stations=stations, sources=sources, frames=len(rows),
            sequences=sum(row['previous_id'] is None for row in rows), gaps=gaps,
            repeated_pixel_frames=repeats,
        )
        write_json(stage / 'manifest.json', rows)
        provenance['manifest_sha256'] = sha256_file(stage / 'manifest.json')
        write_json(stage / 'provenance.json', provenance)
        stage.rename(out)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, help='Directory containing local HDF5 files by basename')
    parser.add_argument('roster', type=Path, help='Text file with stream0-relative paths, one per line')
    parser.add_argument('out', type=Path, help='Fresh output directory')
    args = parser.parse_args()
    report = export(args.raw, args.roster, args.out)
    print(f"{report['frames']} frames, {report['sequences']} sequences, {len(report['stations'])} cameras")


if __name__ == '__main__':
    main()
