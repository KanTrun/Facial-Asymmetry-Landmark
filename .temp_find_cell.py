import json

nb_path = r"D:\DoAn_ComputerVision_Nhom4\notebooks\phase-06-occlusion-handling.ipynb"
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# Find cell-24 (Cell 12: Synthetic occlusion stress test)
for i, cell in enumerate(nb['cells']):
    cell_id = cell.get('id', '')
    if cell_id == 'cell-24':
        print(f"Found cell-24 at index {i}")
        print(f"Cell type: {cell['cell_type']}")
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
            print(f"Source length: {len(source)} chars")
            print(f"First 200 chars: {source[:200]}")
