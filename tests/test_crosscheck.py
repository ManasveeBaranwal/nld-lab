"""The BifurcationKit cross-check: Julia code generation, parsing and comparison (no Julia needed)."""
from nldlab import crosscheck as C
from nldlab.analysis import find_equilibria
from nldlab.systems import ODESystem


def bt():
    return ODESystem(name="bt", states=["x", "y"], params={"mu": -0.1, "nu": -1.0},
                     equations=["y", "mu + nu*x + x**2 - x*y"], param_ranges={"mu": [-0.35, 0.14], "nu": [-2, 0.8]},
                     region={"x": [-1.4, 1.8], "y": [-1.4, 2.0]})


def test_julia_source_has_the_equations_and_both_parameters():
    s = bt()
    code = C.julia_rhs(s)
    assert "u[2]" in code and "p.mu + p.nu .* u[1] + u[1] .^ 2 - u[1] .* u[2]" in code
    starts = C.start_points(s, ["mu", "nu"], s.param_ranges, find_equilibria)
    assert starts["mu"] and starts["nu"]
    job = C.julia_job(s, ["mu", "nu"], s.param_ranges, starts, True)
    assert "PropertyLens{:mu}()" in job and "nld_codim2" in job and job.count("try") == job.count("catch err")


def test_parse_and_compare_agree_and_flag_differences():
    text = "\n".join([
        "1D|mu|hopf|1e-12|0.0,0.0|SuperCritical;-0.5",
        "1D|mu|hopf|1e-12|0.0,0.0|SuperCritical;-0.5",     # the same point from another start: counted once
        "1D|mu|fold|0.1|0.3,0.0|",                         # a point NLD-Lab does not have
        "2D|bt|0.0|0.0|fold",
        "PO|mu|-0.1|0.7|-0.6|7.0|true",
        "ERR|something failed",
    ])
    bk = C.parse(text)
    assert len(bk["one_param"]["mu"]) == 2 and bk["errors"] == ["something failed"]
    ours = {"one_param": {"mu": {"special": [{"kind": "H", "p": 0.0, "x": [0.0, 0.0], "type": "supercritical"}],
                                 "cycles": [{"p": -0.1, "stable": True, "xmax": [0.7, 0.8], "period": 7.0}]}},
            "two_param": {"p1": "mu", "p2": "nu", "codim2": [{"kind": "BT", "p1": 0.0, "p2": 1e-7}]}}
    c = C.compare(ours, bk, {"mu": [-0.35, 0.14], "nu": [-2, 0.8]})
    kinds = {(r["kind"], r["agree"]) for r in c["rows"]}
    assert ("Hopf", True) in kinds and ("Bogdanov-Takens", True) in kinds and ("fold", False) in kinds
    assert c["cycles_agree"] == 1
