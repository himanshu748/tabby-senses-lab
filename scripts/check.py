"""Pair the same injected faults, then optionally check re-simulated results."""
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parents[1]


def read(folder, method, tag):
    path = root / folder / f"closed_loop_{method}{tag}.json"
    return json.loads(path.read_text())


def pairs(tag):
    a, b = [read("replay", m, tag) for m in ("replay", "threshold")]
    assert (a["seed"], a["episodes"]) == (b["seed"], b["episodes"])
    matched = []
    for x, y in zip(a["episodes_detail"], b["episodes_detail"], strict=True):
        for k in ("episode", "fault", "joint", "magnitude", "onset_s"):
            assert x[k] == y[k], (k, x["episode"])
        if x["fault"] != "none":
            assert x["caught"] and y["caught"]
            matched.append((x["delay_s"], y["delay_s"]))
    assert len(matched) == a["summary"]["faults"]
    return np.array(matched).T


if __name__ == "__main__":
    for tag in ("-creep", ""):
        model, rule = pairs(tag)
        lead = rule - model
        samples = np.random.default_rng(17).choice(lead, (10000, len(lead)))
        ci = np.quantile(np.median(samples, axis=1), [.025, .975])
        print(tag or "mixed", "earlier/tied/later", (lead>0).sum(), (lead==0).sum(),
              (lead<0).sum(), "median lead (s)", round(np.median(lead), 3), "95% bootstrap", ci)
        reference = {
            "-creep": [(22, 0, .353, .282), (22, 0, 2.139, .449)],
            "": [(31, 1, .176, 1.526), (31, 0, .229, 1.400)],
        }
        for mode, expected in zip(("replay", "threshold"), reference[tag]):
            s = read("replay", mode, tag)["summary"]
            measured = tuple(s[k] for k in ("faults_caught", "false_switches_total",
                                            "median_delay_s", "mean_err_mm"))
            assert measured[:2] == expected[:2]
            np.testing.assert_allclose(measured[2:], expected[2:], atol=.001, rtol=0)
            print(mode + tag, "verified")
