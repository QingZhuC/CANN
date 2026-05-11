#!/usr/bin/env python3
import argparse
import json
import math
import random
from typing import Iterable, List, Sequence, Tuple


CLAMP_MIN = -3.92
CLAMP_MAX = 3.92

P0 = 29639.384698
P1 = 5063.7915060
P2 = 1393.8061484
P3 = 101.62808918
P4 = 7.5517016694
P5 = 0.053443748819

Q0 = 26267.224157
Q1 = 13243.365831
Q2 = 3023.1248150
Q3 = 398.56963806
Q4 = 31.212858877

ABS_TOL = 1e-4
REL_TOL = 1e-4
REL_EPS = 1e-10


def flatten_size(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def erf_impl(x: float) -> float:
    x = max(min(x, CLAMP_MAX), CLAMP_MIN)
    t = x * x

    p = t * P5 + P4
    p = p * t + P3
    p = p * t + P2
    p = p * t + P1
    p = p * t + P0
    p = p * x

    q = t + Q4
    q = q * t + Q3
    q = q * t + Q2
    q = q * t + Q1
    q = q * t + Q0
    return p / q


def max_errors(xs: Iterable[float], ys: Iterable[float], refs: Iterable[float]) -> Tuple[float, float, int]:
    max_abs_err = 0.0
    max_rel_err = 0.0
    worst_idx = -1
    for idx, (x, y, ref) in enumerate(zip(xs, ys, refs)):
        abs_err = abs(y - ref)
        rel_err = abs_err / max(abs(ref), REL_EPS)
        if abs_err > max_abs_err or (abs_err == max_abs_err and rel_err > max_rel_err):
            max_abs_err = abs_err
            max_rel_err = rel_err
            worst_idx = idx
    return max_abs_err, max_rel_err, worst_idx


def linspace(start: float, stop: float, count: int) -> List[float]:
    if count <= 1:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + i * step for i in range(count)]


def make_random_values(low: float, high: float, count: int, seed: int) -> List[float]:
    rng = random.Random(seed)
    return [rng.uniform(low, high) for _ in range(count)]


def make_normal_values(mean: float, std: float, count: int, seed: int) -> List[float]:
    rng = random.Random(seed)
    return [rng.gauss(mean, std) for _ in range(count)]


def make_case(name: str, shape: Sequence[int], values: List[float]) -> dict:
    if len(values) != flatten_size(shape):
        raise ValueError(f"case {name} expects {flatten_size(shape)} values, got {len(values)}")
    return {"name": name, "shape": list(shape), "values": values}


def build_doc_cases() -> List[dict]:
    cases = []

    for n in [1, 3, 31, 33, 65, 127, 129, 1025]:
        values = make_random_values(-3.0, 3.0, n, seed=1000 + n)
        cases.append(make_case(f"shape_1d_{n}", [n], values))

    for shape in ([2, 17], [4, 33], [2, 3, 5], [2, 3, 4, 5]):
        count = flatten_size(shape)
        values = make_random_values(-3.0, 3.0, count, seed=2000 + count)
        cases.append(make_case(f"shape_{'x'.join(map(str, shape))}", shape, values))

    for n in [257, 511]:
        values = linspace(-0.1, 0.1, n)
        cases.append(make_case(f"linear_zone_{n}", [n], values))

    for n in [257, 513]:
        values = linspace(-3.0, 3.0, n)
        cases.append(make_case(f"main_zone_{n}", [n], values))

    sat_values = linspace(-10.0, -3.0, 257) + linspace(3.0, 10.0, 257)
    cases.append(make_case("saturation_zone", [len(sat_values)], sat_values))

    boundary_values = [
        -10.0, -4.0, -3.9201, -3.92, -3.9199,
        -3.0, -2.0, -1.0, -0.1, -1e-4, 0.0, 1e-4, 0.1, 1.0, 2.0, 3.0,
        3.9199, 3.92, 3.9201, 4.0, 10.0,
    ]
    cases.append(make_case("boundary_points", [len(boundary_values)], boundary_values))

    values = make_normal_values(0.0, 2.0, 1025, seed=3001)
    cases.append(make_case("normal_dist_1025", [1025], values))

    return cases


def eval_case(case: dict, actual_values: Sequence[float] = None) -> dict:
    xs = case["values"]
    refs = [math.erf(x) for x in xs]
    impl = [erf_impl(x) for x in xs] if actual_values is None else list(actual_values)
    max_abs_err, max_rel_err, worst_idx = max_errors(xs, impl, refs)

    result = {
        "name": case["name"],
        "shape": case["shape"],
        "count": len(xs),
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "pass_abs": max_abs_err < ABS_TOL,
        "pass_rel": max_rel_err < REL_TOL,
    }
    if worst_idx >= 0:
        result["worst"] = {
            "index": worst_idx,
            "x": xs[worst_idx],
            "y": impl[worst_idx],
            "ref": refs[worst_idx],
            "abs_err": abs(impl[worst_idx] - refs[worst_idx]),
            "rel_err": abs(impl[worst_idx] - refs[worst_idx]) / max(abs(refs[worst_idx]), REL_EPS),
        }
    return result


def print_report(results: Sequence[dict]) -> None:
    overall_ok = True
    for result in results:
        ok = result["pass_abs"] and result["pass_rel"]
        overall_ok = overall_ok and ok
        status = "PASS" if ok else "FAIL"
        print(
            f"{status:4} {result['name']:20} shape={result['shape']} count={result['count']} "
            f"max_abs={result['max_abs_err']:.3e} max_rel={result['max_rel_err']:.3e}"
        )
        if not ok and "worst" in result:
            worst = result["worst"]
            print(
                f"     worst idx={worst['index']} x={worst['x']:.8f} y={worst['y']:.8f} "
                f"ref={worst['ref']:.8f} abs={worst['abs_err']:.3e} rel={worst['rel_err']:.3e}"
            )
    print(f"\noverall: {'PASS' if overall_ok else 'FAIL'}")


def load_actual_outputs(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("actual output file must be a JSON object keyed by case name")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the documented Erf approximation and/or compare actual outputs.")
    parser.add_argument(
        "--actual-json",
        help=(
            "Optional JSON file keyed by case name. Each value must contain a flat array of output values. "
            "When omitted, the script self-checks the current approximation against math.erf."
        ),
    )
    parser.add_argument("--dump-cases", help="Optional path to dump the generated input cases as JSON.")
    args = parser.parse_args()

    cases = build_doc_cases()
    if args.dump_cases:
        with open(args.dump_cases, "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=2)

    actual_outputs = load_actual_outputs(args.actual_json) if args.actual_json else None
    results = []
    for case in cases:
        actual_values = None
        if actual_outputs is not None:
            payload = actual_outputs.get(case["name"])
            if payload is None:
                raise KeyError(f"missing case in actual output json: {case['name']}")
            if isinstance(payload, dict):
                actual_values = payload.get("values")
            else:
                actual_values = payload
            if actual_values is None:
                raise ValueError(f"missing values for case: {case['name']}")
            if len(actual_values) != len(case["values"]):
                raise ValueError(
                    f"case {case['name']} output length mismatch: expected {len(case['values'])}, got {len(actual_values)}"
                )
        results.append(eval_case(case, actual_values=actual_values))

    print_report(results)
    return 0 if all(r["pass_abs"] and r["pass_rel"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
