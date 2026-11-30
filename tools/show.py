"""Print text outputs and errors of an executed notebook (for checking)."""
import sys
import nbformat
nb = nbformat.read(sys.argv[1], as_version=4)
for i, c in enumerate(nb.cells):
    if c.cell_type != "code":
        continue
    for o in c.outputs:
        if o.output_type == "stream":
            print(f"[{i}]", o.text.rstrip()[:1500])
        elif o.output_type == "error":
            print(f"[{i}] ERROR {o.ename}: {o.evalue}")
        elif o.output_type in ("execute_result",) and "text/plain" in o.data:
            print(f"[{i}] =>", o.data["text/plain"][:600])
