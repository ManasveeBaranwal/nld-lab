"""Runs SymPy work in its own process (see nldlab.analysis.symbolic and nldlab.analysis.critical)."""
import pickle
import sys


def main() -> None:
    args = pickle.loads(sys.stdin.buffer.read())
    spec, timeout = args[0], args[1]
    from nldlab.systems import ODESystem
    system = ODESystem.from_dict(spec)
    if len(sys.argv) > 1 and sys.argv[1] == "firstlook":
        import json
        from nldlab.analysis.firstlook import first_look_inline
        out = first_look_inline(system, timeout, args[2] if len(args) > 2 else None)
        sys.stdout.buffer.write(json.dumps(out, default=float).encode())
        sys.stdout.flush()
        return
    if len(sys.argv) > 1 and sys.argv[1] == "critical":
        from nldlab.analysis.critical import critical_inline, to_plain
        out = to_plain(critical_inline(system, timeout))
    else:
        from nldlab.analysis.symbolic import _summary_inline
        out = _summary_inline(system, timeout)
    sys.stdout.buffer.write(pickle.dumps(out))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
