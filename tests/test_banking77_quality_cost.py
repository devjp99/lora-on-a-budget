import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("qc", Path("scripts/banking77_quality_cost.py"))
qc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qc)


def row(name, acc, cost):
    r = {"setup": name, "test_accuracy_mean": acc}
    for col, _ in qc.AXES[1:]:
        r[col] = cost
    return r


def test_cheaper_and_better_dominates():
    a, b = row("a", 90.0, 10.0), row("b", 91.0, 5.0)
    res = qc.pareto([a, b])
    assert res["a"] == {"dominated": True, "dominated_by": ["b"]}
    assert res["b"]["dominated"] is False


def test_trade_off_is_not_dominated():
    a, b = row("a", 93.0, 10.0), row("b", 90.0, 5.0)
    res = qc.pareto([a, b])
    assert not res["a"]["dominated"] and not res["b"]["dominated"]


def test_identical_rows_do_not_dominate_each_other():
    res = qc.pareto([row("a", 90.0, 5.0), row("b", 90.0, 5.0)])
    assert not res["a"]["dominated"] and not res["b"]["dominated"]
