# Vendored dataset-agnostic core (pinned snapshot)

Byte-identical copy of the eICU pipeline's shared SOFA / label / feature /
training logic, snapshotted from `/home/harry/MGB-main/z01_harrydata/prism_eicu` on 2026-06-19 14:25.

Reason: the prism_eicu source was being actively refactored in parallel (its
build_features signature changed twice within ~30 min). Pinning a snapshot keeps
the MIMIC pipeline reproducible and insulated while staying byte-identical to the
eICU core at snapshot time (`divergence is a bug`). To re-sync, re-copy the six
modules and re-run the MIMIC pipeline.

Source file mtimes at snapshot:
  2026-06-19_14:22:15 /home/harry/MGB-main/z01_harrydata/prism_eicu/eicu_features.py
  2026-06-19_12:12:32 /home/harry/MGB-main/z01_harrydata/prism_eicu/eicu_labels.py
  2026-06-19_13:45:35 /home/harry/MGB-main/z01_harrydata/prism_eicu/eicu_shard.py
  2026-06-19_12:04:33 /home/harry/MGB-main/z01_harrydata/prism_eicu/eicu_sofa_config.py
  2026-06-19_13:45:57 /home/harry/MGB-main/z01_harrydata/prism_eicu/eicu_sofa.py
  2026-06-19_14:11:57 /home/harry/MGB-main/z01_harrydata/prism_eicu/eicu_train_baseline.py
