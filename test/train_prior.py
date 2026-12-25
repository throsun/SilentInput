import argparse
from pathlib import Path
import engine_path  # noqa
from engine_path import DATA, REPO
from prior import NGramPrior, parse_rime
RIME = REPO / "data" / "ime" / "pinyin" / "pinyin_simp.dict.yaml"
OUT = DATA / "prior" / "zh.ngram.json.gz"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--rime", type=Path, default=RIME)
    cli.add_argument("--corpus", type=Path)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    if not args.rime.is_file(): raise SystemExit(f"Missing Rime dict: {args.rime}")
    words = list(parse_rime(args.rime))
    sentences = [ln for ln in args.corpus.read_text(encoding="utf-8").splitlines() if ln.strip()] if args.corpus else []
    prior = NGramPrior.train(words=words, sentences=sentences)
    prior.save(args.out)
    print(f"trained {len(words)} words + {len(sentences)} sentences -> {args.out} ({args.out.stat().st_size/1e6:.2f} MB), vocab={prior.vocab}")
    for probe in ("公园", "公辕", "我们下午三点见面"):
        print(f"  log_prior({probe!r}) = {prior.log_prior(probe):.2f}")


if __name__ == "__main__":
    main()
