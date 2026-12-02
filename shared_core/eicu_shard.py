"""
Memory-bounded sharding of the 96M-row measurements parquet.

A single streaming pass (pyarrow row-group batches) routes every row to one of
K shards by ``visit_id % K`` -- so all of a visit's measurements land in the
same shard.  Peak memory = one batch (~50MB), regardless of total size.
Downstream SOFA / feature builders then process one shard at a time.
"""

from __future__ import annotations

import glob
import os

import pyarrow as pa
import pyarrow.parquet as pq

SHARD_FMT = "meas_shard_{:02d}.parquet"


def shard_measurements(meas_path: str, out_dir: str, K: int = 32,
                       batch_rows: int = 2_000_000) -> int:
    for f in glob.glob(os.path.join(out_dir, "meas_shard_*.parquet")):
        os.remove(f)
    pf = pq.ParquetFile(meas_path)
    writers: dict[int, pq.ParquetWriter] = {}
    n = 0
    for batch in pf.iter_batches(batch_size=batch_rows,
                                 columns=["visit_id", "time", "measure", "value"]):
        df = batch.to_pandas()
        df["measure"] = df["measure"].astype(str)   # avoid per-batch dict-schema drift
        df["shard"] = (df["visit_id"].to_numpy() % K)
        n += len(df)
        for s, sub in df.groupby("shard"):
            tbl = pa.Table.from_pandas(sub.drop(columns="shard"), preserve_index=False)
            if s not in writers:
                writers[s] = pq.ParquetWriter(
                    os.path.join(out_dir, SHARD_FMT.format(int(s))), tbl.schema)
            writers[s].write_table(tbl)
    for w in writers.values():
        w.close()
    print(f"  sharded {n:,} measurements into {len(writers)} shards (K={K})", flush=True)
    return K


def shard_path(out_dir: str, i: int) -> str:
    return os.path.join(out_dir, SHARD_FMT.format(i))
