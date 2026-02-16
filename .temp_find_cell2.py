import json

nb_path = r"D:\DoAn_ComputerVision_Nhom4\notebooks\phase-06-occlusion-handling.ipynb"
with open(nb_path, encoding='utf-8') as f:
    nb = json.load(f)

# Find cell with "Synthetic occlusion stress test"
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
        if 'Synthetic occlusion stress test' in source and 'CORRECTED' in source:
            print(f"Found Cell 12 at index {i}")
            print(f"Cell ID: {cell.get('id', 'NO ID')}")
            print(f"Source starts with: {source[:150]}")
            break
