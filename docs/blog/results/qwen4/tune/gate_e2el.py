"""Keep rule on median_e2el, computed from the raw CSVs (not the workflow's gate).
Rule: >=2 samples a side, lower median wins, gain > max(spread_base, spread_cand, 1%)."""
import csv, statistics as st

def e2el(f):
    # The -o CSVs accumulate rows across attempts; the latest matching row is this run.
    rows = [r for r in csv.DictReader(open(f)) if r["metric"] == "median_e2el"]
    return float(rows[-1]["performance"])

base = [e2el(f) for f in ["perf_tune_baseline_r1.csv", "perf_tune_baseline_r2.csv"]]
cand = [e2el(f) for f in ["perf_tune_c1-cudagraph-full_r1.csv", "perf_tune_c1-cudagraph-full_r2.csv"]]
bm, cm = st.median(base), st.median(cand)
bs = (max(base) - min(base)) / bm
cs = (max(cand) - min(cand)) / cm
gain = (bm - cm) / bm
need = max(bs, cs, 0.01)
print("baseline ", [round(x, 2) for x in base], "median", round(bm, 2), "spread %.2f%%" % (bs * 100))
print("candidate", [round(x, 2) for x in cand], "median", round(cm, 2), "spread %.2f%%" % (cs * 100))
print("gain %.2f%%  needs > %.2f%%  ->  %s" % (gain * 100, need * 100, "KEEP" if gain > need else "DROP"))
