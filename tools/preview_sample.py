"""Print one deterministic R-gram evaluation sample without loading an NPU model."""
import argparse, json, sys, os
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from third_party.rwkv_lm_v7.tokenizer import TRIE_TOKENIZER
from rwkv_rosa.native.needle_eval import build_case, clean_decode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "evaluation_manifest.json").read_text())
    if not 0 <= args.index < len(manifest["cases"]):
        parser.error("index out of range")
    spec = manifest["cases"][args.index]
    tok = TRIE_TOKENIZER(str(ROOT / "src/rwkv_vocab_v20230424.txt"))
    case = build_case(tok, spec["length"], spec["depth"], spec["seed"], spec["difficulty"], prompt_template="rwkv")
    target = clean_decode(tok, case["stem_ids"][case["needle_start"]:case["needle_start"] + case["needle_tokens"]])
    qa = clean_decode(tok, case["suffix_ids"]["qa"])
    prefix = clean_decode(tok, case["suffix_ids"]["exact_prefix"])
    assert len(case["stem_ids"]) == spec["length"]
    assert case["secret"] not in qa and case["secret"] not in prefix
    print("R-gram evaluation sample")
    print("index:", args.index)
    print("length_tokens:", len(case["stem_ids"]))
    print("depth:", spec["depth"])
    print("seed:", spec["seed"])
    print("key:", case["key"])
    print("reference_secret:", case["secret"])
    print("answer_tokens:", len(case["answer_ids"]))
    print("needle_start:", case["needle_start"])
    print("stem_sha256:", case["stem_sha256"])
    print("document_excerpt:\n" + clean_decode(tok, case["stem_ids"][:180]))
    print("target_record:\n" + target)
    print("qa_input_suffix:\n" + qa)
    print("completion_input_suffix:\n" + prefix)
    print("reference_secret_is_scoring_only: true")

if __name__ == "__main__":
    main()
