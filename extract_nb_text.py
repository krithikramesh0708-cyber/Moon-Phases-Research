import json
import os

def extract_tables():
    path = '/Users/krithikramesh/Antigravity/AP Research - Moon Phases/master_backtest_2011_2025 copy.ipynb'
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return

    with open(path, 'r') as f:
        nb = json.load(f)

    print("--- EXTRACTED RESULTS ---")
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            for output in cell.get('outputs', []):
                if output.get('output_type') == 'stream':
                    print("".join(output.get('text', [])))
                elif output.get('output_type') == 'display_data':
                    data = output.get('data', {})
                    if 'text/plain' in data:
                        print("".join(data['text/plain']))
                elif output.get('output_type') == 'execute_result':
                    data = output.get('data', {})
                    if 'text/plain' in data:
                        print("".join(data['text/plain']))
    print("--- END OF RESULTS ---")

if __name__ == "__main__":
    extract_tables()
