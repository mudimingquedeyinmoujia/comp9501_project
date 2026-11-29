import sys
from pathlib import Path

def init_project_paths(relative_dirs=None):
    project_root = Path(__file__).resolve().parent
    paths_to_add = [project_root]
    if relative_dirs:
        for r_dir in relative_dirs:
            target_path = project_root / r_dir
            paths_to_add.append(target_path)

    for path in reversed(paths_to_add):
        path_str = str(path.resolve())
        if path_str not in sys.path:
            sys.path.insert(0, path_str)