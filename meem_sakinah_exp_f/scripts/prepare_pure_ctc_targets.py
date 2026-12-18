"""Step 1 for exp_f_ctc_only: Build cache/v2_pure_ctc_targets.jsonl matching Hugging Face v2.0.0-pure-ctc."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(r"E:\Muaalem_Tajweed_Dataset\comprehensive_meem_v2")
sys.path.insert(0, str(ROOT / "hf_export"))

from build_and_upload_hf_dataset import load_vocab_and_sifat_maps, rewrite_pure_ctc_target

SRC_JSONL = ROOT / "cache" / "v2_resolved_targets.jsonl"
OUT_JSONL = ROOT / "cache" / "v2_pure_ctc_targets.jsonl"


def main() -> None:
    vocab, _ = load_vocab_and_sifat_maps()
    rewritten_counts = Counter()
    mask_counts = Counter()
    total = 0

    with open(SRC_JSONL, encoding="utf-8") as fin, open(OUT_JSONL, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            new_ph, new_lti, new_mask, rewritten, _ = rewrite_pure_ctc_target(r, vocab)
            r["target_phonemes"] = new_ph
            r["level_token_ids"] = new_lti
            r["ctc_loss_mask"] = int(new_mask)
            r["aux_loss_mask"] = 0  # Explicitly zeroed: pure 11-CTC-head training only
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            total += 1
            if rewritten:
                rewritten_counts[(r["actual_realization"], r["acoustic_ghunnah"])] += 1
            mask_counts[(r["split"], int(new_mask))] += 1

    print(f"Wrote {total} rows -> {OUT_JSONL}")
    print("Rewritten shortened/absent-Ghunnah categories:", dict(rewritten_counts))
    print("Split x ctc_loss_mask:", dict(mask_counts))


if __name__ == "__main__":
    main()
