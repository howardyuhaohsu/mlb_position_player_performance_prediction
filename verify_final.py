"""Execute the final report in a fresh kernel from the repository root."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root = Path(__file__).resolve().parent
path = root / 'final_project.ipynb'
nb = nbformat.read(path, as_version=4)
nbformat.validate(nb)
NotebookClient(nb, timeout=600, kernel_name='mlb-final', resources={'metadata': {'path': str(root)}}).execute()
nbformat.validate(nb)
nbformat.write(nb, path)
print(f'PASS: {sum(c.cell_type == "code" for c in nb.cells)} code cells executed; outputs saved to {path.name}')
