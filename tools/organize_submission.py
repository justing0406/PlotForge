# AI-assisted submission migration; see ATTRIBUTION.md.
"""Move the package into src/ while preserving existing imports on macOS/Linux.
Run from the repository root. Review the dry run and make a backup first.
No data, experiment artifacts, or git history are deleted.
"""
import argparse
from pathlib import Path
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--apply', action='store_true')
a = p.parse_args()
root = Path.cwd()
package = root/'plotforge'
target = root/'src'/'plotforge'
changes = {
    'app5.py': ('ROOT=Path(__file__).resolve().parent.parent', 'ROOT=Path(__file__).resolve().parents[2]'),
    'filmstudy.py': ('CORPUS=Path(__file__).resolve().parent.parent', 'CORPUS=Path(__file__).resolve().parents[2]'),
    'retrieval.py': ('DEFAULT_DATA = Path(__file__).resolve().parents[1]', 'DEFAULT_DATA = Path(__file__).resolve().parents[2]'),
}
if not (root/'README.md').is_file() or not (root/'tests').is_dir():
    raise SystemExit('Run from the PlotForge repository root.')
if package.is_symlink() and package.resolve()==target.resolve() and target.is_dir():
    print('Already migrated.'); raise SystemExit(0)
if not package.is_dir() or target.exists() or target.is_symlink():
    raise SystemExit('Unexpected layout; nothing changed. Inspect plotforge and src/plotforge.')
originals = {}
for name, (old,new) in changes.items():
    path = package/name
    contents=path.read_text(encoding='utf8')
    if contents.count(old)!=1:
        raise SystemExit(f'Unexpected source in {path}; nothing changed. Manual review required.')
    originals[name]=contents
print('Move plotforge/ to src/plotforge/; add relative symlink plotforge -> src/plotforge.')
print('Adjust repository-root lookups in app5.py, filmstudy.py, retrieval.py.')
if not a.apply:
    print('Dry run. Pass --apply after backing up the repository.'); raise SystemExit(0)
(root/'src').mkdir(exist_ok=True)
package.rename(target)
try:
    for name,(old,new) in changes.items():
        (target/name).write_text(originals[name].replace(old,new,1),encoding='utf8')
    package.symlink_to('src/plotforge',target_is_directory=True)
except Exception:
    if package.is_symlink(): package.unlink()
    for name,contents in originals.items(): (target/name).write_text(contents,encoding='utf8')
    target.rename(package)
    raise
print('Migration completed. Run the full regression suite and check git status.')
