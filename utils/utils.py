import json

def dump_json(file, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(file, f, indent=4, ensure_ascii=False)
    print("Saved json to path: " + str(path))

def load_json(path):
    with open(path, 'rb') as f:
        data = json.load(f)
    print("Loaded json from path: " + str(path))
    return data