#!/usr/bin/env python
"""Tensorize an external site's tokenized stages with the MGB vocabulary.

ETHOS's own final step calls `code.replace_strict(vocab.stoi)` with no default, so a single code the
MGB vocabulary never saw aborts the whole site.  Two such codes appear for MIMIC-IV:
  * `SOFA` -- ICUStayData.process attaches it when the stay id is found in the SOFA table ethos
    ships for MIMIC; MGB's dense stay ids never match, so MGB has no SOFA token at all.
  * `BMI//Q1` -- MGB's BMI quantile breaks leave bucket Q1 empty, MIMIC populates it.
Both are dropped here (75k of ~250M rows, 0.03%): an MGB-trained model has no embedding for them.
Static tokens cannot simply be dropped (ETHOS requires a fixed-length static context), so an
out-of-vocabulary static token is replaced by the nearest in-vocabulary token of the same prefix.

Run (ethos env): python tensorize_ext.py <site>
"""
from __future__ import annotations
import glob, pickle, sys
from pathlib import Path
import polars as pl
from ethos.datasets import TimelineDataset
from ethos.vocabulary import Vocabulary

TOK = Path("/data/nguyenha/bfm/clones/ethos-ares/data/tokenized")


def nearest(code: str, vocab: set[str]) -> str | None:
    pre = code.rsplit("//", 1)[0]
    cands = sorted(c for c in vocab if c.startswith(pre + "//"))
    if not cands:
        return None
    try:  # numeric-suffix vocabularies (Q1..Q10): pick the closest bucket
        n = int(code.rsplit("Q", 1)[1])
        cands_n = [(abs(int(c.rsplit("Q", 1)[1]) - n), c) for c in cands if c.rsplit("Q", 1)[-1].isdigit()]
        if cands_n:
            return min(cands_n)[1]
    except (ValueError, IndexError):
        pass
    return cands[0]


def main(site: str):
    out_dir = TOK / f"{site}_all" / "all"
    vocab = Vocabulary.from_path(str(TOK / "mgb" / "train"))
    known = set(vocab.stoi)
    stages = sorted(p for p in out_dir.iterdir() if p.is_dir() and p.name[0].isdigit())
    last = [p for p in stages if "inject_time_intervals" in p.name][-1]
    print(f"[{site}] tensorizing from {last.name} with the MGB vocabulary ({len(known)} tokens)")

    # --- static data: replace out-of-vocabulary tokens (fixed-length context, cannot drop) ---
    sp = out_dir / "static_data.pickle"
    static = pickle.load(sp.open("rb"))
    fixed = 0
    for pid, entries in static.items():
        for key, obj in entries.items():
            codes = list(obj["code"])
            for i, c in enumerate(codes):
                if isinstance(c, str) and c not in known and not c.startswith("MEDS_BIRTH"):
                    alt = nearest(c, known)
                    if alt:
                        codes[i] = alt; fixed += 1
            obj["code"] = codes
    if fixed:
        pickle.dump(static, sp.open("wb"))
    print(f"[{site}] static tokens remapped: {fixed}")

    # --- timeline: drop out-of-vocabulary events, then tensorize shard by shard ---
    total = dropped = 0
    for f in sorted(last.glob("*.parquet")):
        d = pl.read_parquet(f)
        n0 = d.height
        d = d.filter(pl.col("code").is_in(list(known)))
        total += d.height; dropped += n0 - d.height
        tmp = out_dir / f"_filtered_{f.name}"
        d.write_parquet(tmp)
        TimelineDataset.tensorize(tmp, out_dir / f.name, vocab)
        tmp.unlink()
    print(f"[{site}] tensorized {total:,} events, dropped {dropped:,} out-of-vocabulary "
          f"({dropped / max(1, total + dropped):.3%}) -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1])
