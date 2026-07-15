import nbformat as nbf

def build_notebook(cells, out_path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = []
    for cell_type, source in cells:
        if cell_type == "markdown":
            nb["cells"].append(nbf.v4.new_markdown_cell(source))
        elif cell_type == "code":
            nb["cells"].append(nbf.v4.new_code_cell(source))
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "accelerator": "GPU",
    }
    with open(out_path, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {out_path} ({len(cells)} cells)")
