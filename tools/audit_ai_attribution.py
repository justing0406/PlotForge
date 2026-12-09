# AI-assisted submission utility; review before applying.
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description="List source files missing explicit AI attribution markers. Apply only to explicitly confirmed paths.")
p.add_argument('--apply',nargs='*',default=None,metavar='PATH')
p.add_argument('--apply-known',action='store_true',help='Apply only to byte-identical files from AI-generated patches listed in docs/source_manifest.json')
a=p.parse_args()
root=Path.cwd().resolve()
files=[f.resolve() for base in ('plotforge','tests','tools') if (root/base).is_dir() for f in (root/base).rglob('*') if f.is_file() and f.suffix in ('.py','.js','.html','.css')]
def marked(f):
 text=f.read_text(encoding='utf8')[:1000].lower()
 return any(x in text for x in ('ai-generated','ai-assisted','ai-authored','chatgpt'))
for f in sorted(files):
 if not marked(f):print('REVIEW',f.relative_to(root))
selected=list(a.apply or [])
if a.apply_known:
 manifest=json.loads((root/'docs/source_manifest.json').read_text())
 for raw,meta in manifest.items():
  f=(root/raw).resolve()
  if f in files and meta['patches'] and hashlib.sha256(f.read_bytes()).hexdigest()==meta['sha256']:selected.append(raw)
  elif f in files and not marked(f):print('MANUAL REVIEW (changed or unverified)',raw)
if selected:
 for raw in dict.fromkeys(selected):
  f=(root/raw).resolve()
  if f not in files:raise SystemExit(f'Not a recognized project source: {raw}')
  if marked(f):continue
  s=f.read_text(encoding='utf8');msg='AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.'
  if f.suffix=='.py':
   # Preserve a shebang / encoding declaration if present.
   lines=s.splitlines(keepends=True); n=0
   for i,l in enumerate(lines[:2]):
    if l.startswith('#!') or 'coding:' in l or 'coding=' in l:n=i+1
   lines.insert(n,'# '+msg+'\n');s=''.join(lines)
  elif f.suffix=='.html':s=s.replace('<!doctype html>','<!doctype html><!-- '+msg+' -->',1) if s.startswith('<!doctype html>') else '<!-- '+msg+' -->\n'+s
  else:s='/* '+msg+' */\n'+s
  f.write_text(s,encoding='utf8');print('Marked',f.relative_to(root))
