"""Keep rule on median_tpot: >=2 samples a side, lower median wins, gain > max(spread of each side, 1%).
Spread = (max - min) / median of that side. Run from this directory."""
import csv, statistics as st

def tpot(f):
    return float(next(r["performance"] for r in csv.DictReader(open(f)) if r["metric"] == "median_tpot"))

def side(files):
    xs = [tpot(f) for f in files]
    m = st.median(xs)
    return xs, m, (max(xs) - min(xs)) / m

bx, bm, bs = side(["base_r1.csv", "base_r2.csv", "base_r3.csv"])
ax, am, as_ = side(["aiter_r1.csv", "aiter_r2.csv"])
gain = (bm - am) / bm
need = max(bs, as_, 0.01)
print("baseline  ", [round(x, 3) for x in bx], "median", round(bm, 3), "spread %.2f%%" % (bs * 100))
print("candidate ", [round(x, 3) for x in ax], "median", round(am, 3), "spread %.2f%%" % (as_ * 100))
print("gain %.1f%%  needs > %.2f%%  ->  %s" % (gain * 100, need * 100, "KEEP" if gain > need else "DROP"))
