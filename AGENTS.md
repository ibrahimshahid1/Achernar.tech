# Achernar ML experiments

Use the project in Linear for handoffs and the repository's existing devlog workflow.
Keep training and evaluation datasets off the Mac. The authoritative originals
are on **AchernarData attached to node01**, under `/achernar_training_data`
inside that APFS volume. The Linux reader is read-only. Verify the volume with
`bash /scratch/achernar_ml_runs/manifests/ibr130/volume.sh check` on node01.
Use the [data storage guide](docs/training-data-storage.md) for staged inputs.
Keep new downloads, synthetic sets, image packets, masks, tensors and caches
on node01. Check capacity before staging. Never fall back to a Mac checkout,
temporary folder, Git object store, or a substitute directory under `/Volumes`.
Return small summaries and only the assets needed by requested reviews.
Use the encrypted **Data drive** workspace for persistent intake on node01.
First run `bash /scratch/achernar_ml_runs/manifests/ibr134/mount.sh`.
The private view is `~/.local/share/achernar/datasets`. Read existing
`originals` and `external-20270101` as immutable inputs. Create a fresh
`incoming/<dataset-and-version>` under the mounted view for new imports.
Never write plaintext into `/mnt/data` or use the underlying encrypted
directory as a dataset path. Keep backups separate and Time Machine untouched.

For all new experiments, put run outputs on **node01's SSD** under
`/scratch/achernar_ml_runs/achernar-<family>-runs/<unique-run>`.
Use `bge` for background and star/focus experiments, `fqe` for focus-quality training,
`coc` for cloud and obstruction work, or a new short family name as needed.

- Run `python3 -m ml.run_storage <family> <issue-and-run-name>` on node01 to allocate
  a fresh directory. Pass a child path to commands that require a nonexistent output.
  Check free space before large jobs. Other compute nodes may have different local
  storage at the same path. Verify the mount or copy their results back and check
  digests before retiring temporary files.
- Keep checkpoints, predictions, receipts, evaluation outputs and reproducibility
  inputs together. Record the run path, code revision and data identity in Linear.
  Do not create new runs in the old Mac sibling folders or in Git. Small reports
  and portfolio images may be mirrored locally.
- The archive of previous node01 cloud runs is under `achernar-coc-runs/legacy-ibr78`.
  Historical Mac paths and environments in the copied BGE/FQE trees are provenance.
  Use Linux environments on node01. Leave immutable receipts unchanged.
- Follow [ML storage guidance](ml/README.md#experiment-storage) and the existing
  data split rules. The raw data drive and installed model paths stay separate.
