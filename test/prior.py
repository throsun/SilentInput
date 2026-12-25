import gzip, json, math
from collections import defaultdict
from pathlib import Path
BOS = "\x02"; EOS = "\x03"
LAMBDA = (0.5, 0.3, 0.2)   # tri, bi, uni (Jelinek-Mercer)
ADD_K = 0.5


class NGramPrior:
    def __init__(self, uni, bi, tri, vocab):
        self.uni, self.bi, self.tri = uni, bi, tri
        self.bi_tot = defaultdict(float); self.tri_tot = defaultdict(float)
        for k, c in bi.items(): self.bi_tot[k[0]] += c
        for k, c in tri.items(): self.tri_tot[k[:2]] += c
        self.n1 = sum(uni.values()); self.vocab = vocab; self._p1_cache = {}

    def _p1(self, char):
        v = self._p1_cache.get(char)
        if v is None:
            v = (self.uni.get(char, 0.0) + ADD_K) / (self.n1 + ADD_K * self.vocab)
            self._p1_cache[char] = v
        return v

    def _p2(self, prev, char, p1):
        row = self.bi_tot.get(prev, 0.0)
        if not row: return p1
        return (self.bi.get(prev + char, 0.0) + ADD_K * self.vocab * p1) / (row + ADD_K * self.vocab)

    def _p3(self, prev2, prev, char, p2):
        row = self.tri_tot.get(prev2 + prev, 0.0)
        if not row: return p2
        return (self.tri.get(prev2 + prev + char, 0.0) + ADD_K * self.vocab * p2) / (row + ADD_K * self.vocab)

    def log_prior(self, text):
        seq = BOS + BOS + text + EOS; total = 0.0; l3, l2, l1 = LAMBDA
        for i in range(2, len(seq)):
            c, p, pp = seq[i], seq[i - 1], seq[i - 2]
            p1 = self._p1(c); p2 = self._p2(p, c, p1); p3 = self._p3(pp, p, c, p2)
            total += math.log(l3 * p3 + l2 * p2 + l1 * p1)
        return total

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as h:
            json.dump({"uni": self.uni, "bi": self.bi, "tri": self.tri, "vocab": self.vocab}, h, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as h:
            p = json.load(h)
        return cls(p["uni"], p["bi"], p["tri"], p["vocab"])

    @classmethod
    def train(cls, words=None, sentences=None):
        uni, bi, tri = defaultdict(float), defaultdict(float), defaultdict(float)

        def add(sequence, weight):
            seq = BOS + BOS + sequence + EOS
            for i in range(2, len(seq)):
                c, p, pp = seq[i], seq[i - 1], seq[i - 2]
                uni[c] += weight; bi[p + c] += weight; tri[pp + p + c] += weight

        for text, weight in words or ():
            if text and weight > 0: add(text, float(weight))
        for s in sentences or ():
            s = s.strip()
            if s: add(s, 1.0)
        return cls(dict(uni), dict(bi), dict(tri), len(uni) + 1)


def parse_rime(path):
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#") or line in ("---", "..."): continue
        parts = line.split("\t")
        if len(parts) < 3: continue
        word, weight = parts[0], parts[-1]
        if not all("\u4e00" <= c <= "\u9fff" for c in word): continue
        try: yield word, int(weight)
        except ValueError: continue
