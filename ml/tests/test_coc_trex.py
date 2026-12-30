"""TREx intake must preserve source RGB, identity and temporal gaps."""
from datetime import timedelta
import json

import numpy as np
from PIL import Image
import pytest

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_trex as trex

h5py = pytest.importorskip('h5py')


def archive_path(minute):
    return f'2024/01/01/gill_rgb-04/ut06/20240101_06{minute:02d}_gill_rgb-04_full.h5'


def make_minute(root, minute, offsets, *, site='gill', dtype=np.uint8):
    source = trex.archive_minute(archive_path(minute))
    path = root / source.archive_path.rsplit('/', 1)[-1]
    rgb = np.zeros((*trex.FRAME_SHAPE, len(offsets)), dtype=dtype)
    timestamps = []
    with h5py.File(path, 'w') as handle:
        metadata = handle.create_group('metadata')
        metadata.create_dataset('file', shape=(0,)).attrs.update(
            project_unique_id='trex', site_unique_id=site, imager_unique_id='rgb-04',
            camera_serial='001', lens_serial='002', geographic_latitude='56.37', geographic_longitude='-94.64',
        )
        for index, offset in enumerate(offsets):
            rgb[0, 0, :, index] = (1, 40, 170 + minute)
            rgb[-1, -1, :, index] = (70 + index, 19, 2)
            start = source.start + timedelta(seconds=offset)
            stamp = trex.iso(start)
            timestamps.append(stamp)
            metadata.create_dataset(f'frame/frame{index}', shape=(0,)).attrs.update(
                image_request_start_timestamp=stamp, image_effective_end_timestamp=trex.iso(start + timedelta(seconds=2)),
                mode_unique_id='full', shutter_state='open',
            )
        handle.create_dataset('data/images', data=rgb)
        handle.create_dataset('data/timestamp', data=timestamps, dtype=h5py.string_dtype())
    return path, rgb


def test_export_preserves_raster_checksums_and_gaps(tmp_path):
    roster = tmp_path / 'archive-paths.txt'
    roster.write_text('\n'.join(archive_path(minute) for minute in (2, 0, 1)))
    first, rgb = make_minute(tmp_path, 0, [54.1, 57.1])
    make_minute(tmp_path, 1, [0.2, 6.2])
    make_minute(tmp_path, 2, [0.3])
    out = tmp_path / 'pilot'
    audit = trex.export(tmp_path, roster, out)
    manifest = out / 'manifest.json'
    rows = json.loads(manifest.read_text())
    assert audit['frames'] == 5 and audit['sequences'] == 3
    assert [r['previous_id'] for r in rows] == [None, rows[0]['id'], rows[1]['id'], None, None]
    assert [r['sequence'] for r in rows] == [rows[0]['id']] * 3 + [rows[3]['id'], rows[4]['id']]
    assert [gap['missing_slots'] for gap in audit['gaps']] == [1, 17]
    assert audit['sources'][0]['sha256'] == sha256_file(first)
    assert audit['sources'][1]['missing_slots'][:3] == [1, 3, 4]
    assert audit['manifest_sha256'] == sha256_file(manifest)
    assert [r['utc'] for r in rows[:3]] == [
        '2024-01-01T06:00:54.100000Z', '2024-01-01T06:00:57.100000Z', '2024-01-01T06:01:00.200000Z',
    ]
    png = out / rows[0]['path']
    assert rows[0]['png_sha256'] == sha256_file(png)
    with Image.open(png) as image:
        assert image.mode == 'RGB' and image.size == (553, 480)
        np.testing.assert_array_equal(image, rgb[..., 0])
    with pytest.raises(FileExistsError):
        trex.export(tmp_path, roster, out)


@pytest.mark.parametrize(('offsets', 'kwargs', 'error'), [
    ([0, 0], {}, 'duplicated'),
    ([0, 2], {}, 'off nominal cadence'),
    ([0], {'site': 'rabb'}, 'camera identity'),
    ([0], {'dtype': np.uint16}, 'native RGB shape'),
])
def test_reject_inconsistent_source(tmp_path, offsets, kwargs, error):
    raw, _ = make_minute(tmp_path, 0, offsets, **kwargs)
    with pytest.raises(ValueError, match=error):
        trex.read_minute(raw, trex.archive_minute(archive_path(0)))


def test_archive_path_cannot_change_camera_or_hour():
    for path in (archive_path(0).replace('/ut06/', '/ut07/'), archive_path(0).replace('/gill_', '/rabb_', 1)):
        with pytest.raises(ValueError, match='directory disagrees'):
            trex.archive_minute(path)


def test_source_timestamp_must_match_frame_metadata(tmp_path):
    raw, _ = make_minute(tmp_path, 0, [0.1])
    with h5py.File(raw, 'r+') as handle:
        handle['metadata/frame/frame0'].attrs['image_request_start_timestamp'] = '2024-01-01T06:00:00.200000Z'
    with pytest.raises(ValueError, match='metadata contradicts'):
        trex.read_minute(raw, trex.archive_minute(archive_path(0)))
