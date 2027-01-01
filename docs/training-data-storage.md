# Achernar training data storage

## Working on node01

Keep the training corpus and derived datasets on node01. The original
`AchernarData` volume contains `/achernar_training_data/public` and
`/achernar_training_data/raws`. The Linux tools read this APFS volume by
identity. The device name can change after reboot. Do not mount the shared
container for writing, reformat it or modify the Time Machine volume.

Run this check over SSH on node01. It opens the correct container read-only,
drops privileges before parsing, checks the volume name and UUID, compares
all public and RAW paths and sizes with the migration inventory and hashes
five manifests. It does not reread every large archive.

```sh
bash /scratch/achernar_ml_runs/manifests/ibr130/volume.sh check
df -h /scratch/achernar_ml_runs
```

### Persistent intake on the Data drive

Use the encrypted dataset workspace on the separate NTFS Data drive, UUID
`F2B83628B835EBAB`. The contents of `/mnt/data/achernar_datasets` are
ciphertext. Access them through the private gocryptfs view as `node_01`.
The view lives under the user's home directory and uses Data drive capacity.
The mount is on demand. Recheck after a reboot or drive reconnection.

```sh
ops=/scratch/achernar_ml_runs/manifests/ibr134
bash "$ops/mount.sh" || exit 1
datasets="$HOME/.local/share/achernar/datasets"
mountpoint -q "$datasets" || exit 1
df -h "$datasets"
```

* Read `originals/public` and `originals/raws` as immutable mirrors of the
  APFS inventory. The source volume remains authoritative. Treat any
  `.pending` directory as incomplete.
* `external-20270101` preserves public input files from IBR-122 through
  IBR-127, including the KHOnet archive and TREx observation windows and
  calibration maps. Its directory names preserve the originating run IDs.
* Check the full mirror with `(cd "$ops" && sha256sum -c receipt.sha256 && python3 check.py originals)`.
  This reads about 98 GB. Use `bash "$ops/external.sh" check` for the external
  archives. Never run a second transfer over an existing archive.
* The mount helper verifies the device, private configuration and unpacked
  gocryptfs binary. Recovery material belongs outside the repository and
  outside the encrypted view. Keep the original encrypted recovery backups.

For **new** data, allocate an empty versioned destination. Verify sufficient
free space for downloaded files, expanded data and temporary files first.

```sh
# After the mount checks above, choose a unique issue and version.
name="ibrNNN-survey-v1"
mkdir "$datasets/incoming/$name" || exit 1
export ACHERNAR_PUBLIC_DATA_ROOT="$datasets/incoming/$name"
```

Public intake refuses direct writes to the shared NTFS filesystem and to
protected mirror paths. Use the mounted view for persistent datasets and
the SSD for bounded per-experiment inputs, results and temporary caches.

### SSD working sets

Reuse hash-verified, split-appropriate inputs where possible. The existing
`/scratch/achernar-ibr78/public` is a partial working set. Treat it as
read-only. KHOnet and TREx inputs remain with their original private
experiments on the SSD. Resolve paths through the recorded run receipts.

For the frozen ML2 development roster, use
`/scratch/achernar_ml_runs/achernar-coc-runs/ibr111-cold-start-20261228T223115Z/fit-assets`.
To reconstruct that view if it is missing, use an empty private SSD run.
The reader verifies each of the 645 images, 645 masks and two metadata
files against the frozen list and APFS inventory. It copies no held-out
images or masks. Keep this view separate from the full public intake.

```sh
mountpoint -q /scratch || exit 1
run=$(python3 -m ml.run_storage coc "$run_name" --minimum-gib 1) || exit 1
bash /scratch/achernar_ml_runs/manifests/ibr130/volume.sh stage-dev "$run" || exit 1
fit="$run/public/lenghu_sky8_human"
```

For a temporary, bounded experiment on node01, choose a fresh run using
[`ml.run_storage`](../ml/README.md#experiment-storage). After checking that
the scratch mount and capacity are correct, create the working directory
and set the variable in the job shell. This example only selects a location.

```sh
mountpoint -q /scratch || exit 1
run=$(python3 -m ml.run_storage coc "$run_name" --minimum-gib "$required_gib") || exit 1
mkdir -m 700 "$run/public" || exit 1
export ACHERNAR_PUBLIC_DATA_ROOT="$run/public"
```

Public intake commands accept `--root` or `ACHERNAR_PUBLIC_DATA_ROOT` and
require an existing directory. They reject an unconfigured destination,
dangling link, Mac internal path or node01 OS filesystem. Validation and
finalization write derived files too. Use a writable working set and keep
the acquisition receipts, source identifiers and split hashes. Stop when
the selected storage is unavailable or short of space. Avoid downloading a
second copy of a source already on AchernarData. A scratch run is working
storage. Back up unique evidence separately before retiring any copy.

Keep new images, model input arrays, intermediate caches, masks, annotation
packets and full prediction tables off the Mac. Copy back small aggregate
reports and just the assets needed for offline review. Local review
directories contain a subset of images and are unsuitable for training.
The separate
`/mnt/data/achernar_ml_backups` directory holds encrypted recovery archives.
Do not place unencrypted private captures on that shared filesystem.

## Original migration and verification

**Complete — October 17, 2026, 8:11 p.m. EDT.** Every one of the 7,049 files
matched its source SHA-256 hash. Directory entry sets, file types, sizes and
permissions also matched. Dataset loading passed through both the explicit
external root and the compatibility links before the internal copies were
removed.

Internal available space rose from **3.47 GB to 102.94 GB** during removal
(an observed increase of 99.47 GB, including filesystem allocation effects and
any concurrent system activity). The migrated file contents total 98.37 GB.
The completion receipt is
`/Volumes/AchernarData/achernar_training_data/migration-2026-10-17/verification.json`.

Loader smoke checks covered samples from all cloud and native AstroM3 splits,
five spread-out Lenghu teacher pairs, SQLite integrity, all teacher holdout-date
exclusions, both hash-bound FQE split registries, and presence of the RAW store
and capture utility. These are storage/adapter checks; no model was trained.
The existing human training eligibility exclusion is preserved: 768 train rows,
767 eligible loader examples, 150 validation and 193 test examples.

## External location

The user approved a separate ordinary APFS volume, **AchernarData**, on the
physical Seagate USB drive that also contains **SEGATE_1TB**. The existing
SEGATE_1TB volume is a protected Time Machine backup volume; it denies creating
ordinary folders. Its ACL and backup contents must not be changed for ML data.

AchernarData has a **400 GB quota**, no reserved allocation, and shares the
container's free space with Time Machine. Creating it did not erase or
repartition the drive. The training data root is:

```text
/Volumes/AchernarData/achernar_training_data/
  public/                     Public sources, prepared datasets, manifests and indexes
  raws/                       Existing local cloud originals and capture utility
  migration-2026-10-17/        SHA-256 inventory, transfer log and verification receipt
```

Volume UUID: `C7A2214B-913A-4A19-91B3-33D6F3FB60BE`.
The protected Time Machine volume retains UUID
`38AB9DB6-503F-4D57-93B4-F7E1939C1E92`.

The migration covers **7,049 files**, **98,372,905,967 logical bytes**
(98.37 GB / 91.62 GiB):

| Folder | Files | Logical bytes |
| --- | ---: | ---: |
| `public` | 6,505 | 86,107,549,487 |
| `raws` | 544 | 12,265,356,480 |

## Historical Mac paths

Compatibility symlinks preserve the existing repository paths:

```text
ml/data/public -> /Volumes/AchernarData/achernar_training_data/public
ml/data/raws   -> /Volumes/AchernarData/achernar_training_data/raws
```

Keep these machine-specific symlinks and all dataset payloads out of Git. The
repository's source code, environments, model artifacts and other data are not
part of this move. Existing manifests, frozen splits, original images, packed
TAR archives and intake receipts retain their contents. Historical absolute
paths in intake receipts describe their original execution location.

The links may be dangling while the drive is attached to node01. Do not
create a replacement directory under `/Volumes/AchernarData` or replace a
link with an internal folder. Run imports on node01.

Run from the repository root with an existing environment containing the ML
dependencies. The full validator writes refreshed derived reports/indexes; the
migration verification receipt describes the initial byte-preserving copy.
Keep all public dataset subfolders together so teacher holdout exclusions can
find the human annotations. Keep the Lenghu TARs packed rather than expanding
another full copy.

## Training implications

External storage is compatible with the current path-based dataset adapters.
Moving unchanged inputs preserves their hashes and frozen partitions. USB/HDD
read speed and random seeks can limit batch loading, especially the Lenghu
image/logit TAR reader. Benchmark an actual training run before changing
workers or caching; a bounded active subset can be staged on a faster SSD if
needed. PyTorch recommends tuning loader workers to the workload and data
location in its [performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html).

Keep the drive connected during data access and eject it after jobs stop.
The adjacent Time Machine volume is on the same physical disk and does not
constitute an independent backup of the relocated local RAW originals.
This storage migration does not establish model quality or hardware qualification.

Apple documents [adding APFS volumes and shared space](https://support.apple.com/guide/disk-utility/add-delete-or-erase-apfs-volumes-dskua9e6a110/mac)
and [using a separate volume alongside Time Machine](https://support.apple.com/guide/mac-help/types-of-disks-you-can-use-with-time-machine-mh15139/mac).
