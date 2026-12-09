"""Local browser annotation interface. AI-generated V3."""
import argparse
import html
import secrets
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from .preferences import connect, save
from .multilevel import load, balanced_pair, LEVELS
from . import quality


def serve(paths, db_path, port, level="trajectory", mode="pair"):
    if mode=="quality" and level!="concept": raise ValueError("Quality mode currently supports concepts only")
    items,groups=load(paths,level)
    with quality.connect(db_path): pass
    token=secrets.token_urlsafe(32)
    esc=html.escape
    def page(body):
        return ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>PlotForge preferences</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#20242a;background:#fafafa}article{background:white;border:1px solid #ddd;border-radius:12px;padding:20px}main{display:grid;grid-template-columns:1fr 1fr;gap:18px}label{display:block;margin:12px 0}textarea{width:100%;box-sizing:border-box}button{padding:12px 22px;background:#173c53;color:white;border:0;border-radius:6px}small{color:#555} @media(max-width:700px){main{grid-template-columns:1fr}}</style><h1>PlotForge · Story preferences</h1>'+body+'</html>').encode()
    class Handler(BaseHTTPRequestHandler):
        def send(self,body,status=200):
            data=page(body); self.send_response(status); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            self.send('<p>Evaluate filmmaking potential, not writing polish. Participation is voluntary; stop anytime. Use a pseudonymous code, not your name. Responses are stored locally. Do not include personal information in comments. For development only.</p><form method="post"><input type="hidden" name="token" value="'+token+'"><label>Participant code <input name="rater" required maxlength="80"></label><label><input type="checkbox" name="consent" required> I agree to contribute these development preferences.</label><button>Begin / resume</button></form>')
        def show_quality(self,rater):
            with quality.connect(db_path) as db:
                k=quality.next_item(db,rater,items)
                count=sum(1 for i, in db.execute('SELECT item FROM quality WHERE rater=?',(rater,)) if i in items)
            if k is None: return self.send('<p>All concepts rated. Thank you.</p>')
            item=items[k]
            hidden=''.join('<input type="hidden" name="'+n+'" value="'+esc(v,quote=True)+'">' for n,v in [('token',token),('rater',rater),('item',k)])
            story=''.join('<p><strong>'+esc(f.replace('_',' ').title())+'</strong> — '+esc(v)+'</p>' for f,v in item['story'].items())
            ratings=''.join('<label><input type="radio" name="rating" value="'+str(i)+'" required> '+esc(label)+'</label>' for i,label in enumerate(['1 — No potential','2 — Uninteresting','3 — Unsure / some potential','4 — Would develop','5 — Excellent'],1))
            tags=''.join('<label><input type="checkbox" name="tag" value="'+esc(t,quote=True)+'"> '+esc(t)+'</label>' for t in quality.TAGS)
            self.send('<small>'+str(count)+' / '+str(len(items))+' individual ratings saved</small><p><strong>Brief:</strong> '+esc(item['brief'])+'</p><article>'+story+'</article><form method="post">'+hidden+'<h3>Is this concept worth developing?</h3>'+ratings+'<h3>Optional feedback tags (mark recognized existing film if applicable)</h3>'+tags+'<label>Why? <textarea name="reason" rows="3" maxlength="2000"></textarea></label><button>Save and continue</button></form>')
        def show_pair(self,rater):
            if mode=='quality': return self.show_quality(rater)
            with connect(db_path) as db:
                pair=balanced_pair(db,rater,items,groups); count=db.execute('SELECT COUNT(*) FROM judgments WHERE rater=?',(rater,)).fetchone()[0]
            if pair is None: return self.send('<p>All comparisons completed. Thank you.</p>')
            a,b=pair; item=items[a]
            def card(k,label): return '<article><h2>Direction '+label+'</h2>'+''.join('<p><strong>'+f.title()+'</strong> — '+esc(items[k]['story'][f])+'</p>' for f in items[k]['story'])+'</article>'
            self.send('<small>'+str(count)+' total judgments saved · Stop anytime</small><p><strong>Brief:</strong> '+esc(item['brief'])+'</p><p><strong>Shared premise:</strong> '+esc(item['premise']['logline'] if item['premise'] else 'Different movies responding to the same brief')+'</p><p>'+esc(item['premise']['central_mechanism'] if item['premise'] else '')+'</p><main>'+card(a,'A')+card(b,'B')+'</main><form method="post">'+''.join('<input type="hidden" name="'+k+'" value="'+esc(v,quote=True)+'">' for k,v in [('token',token),('rater',rater),('a',a),('b',b)])+'<h3>Which direction has greater filmmaking potential?</h3>'+''.join('<label><input type="radio" name="choice" value="'+v+'" required> '+s+'</label>' for v,s in [('A','A'),('B','B'),('tie','Equally promising'),('neither','Neither is promising')])+'<label>Why? (optional)<textarea name="reason" rows="3" maxlength="2000"></textarea></label><button>Save and continue</button></form>')
        def do_POST(self):
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<20000: raise ValueError('Invalid request length')
                raw=parse_qs(self.rfile.read(n).decode()); f={k:v[0] for k,v in raw.items()}
                if f.get('token')!=token: return self.send('Invalid session; reload the page.',403)
                r=f['rater'].strip()
                if not r or len(r)>80: raise ValueError('Invalid participant code')
                if mode=='quality' and 'rating' in f:
                    with quality.connect(db_path) as db: quality.save(db,r,f['item'],int(f['rating']),raw.get('tag',[]),f.get('reason',''),items)
                elif mode=='pair' and 'choice' in f:
                    with connect(db_path) as db: save(db,r,f['a'],f['b'],f['choice'],f.get('reason',''),items)
                elif f.get('consent')!='on': raise ValueError('Consent required')
                self.show_pair(r)
            except sqlite3.IntegrityError: self.show_pair(r)
            except (ValueError,KeyError) as e: self.send('<p>'+esc(str(e))+'</p><a href="/">Restart</a>',400)
    print(f'Open http://127.0.0.1:{port} — {len(items)} {level} items; Ctrl+C to stop.',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--runs',nargs='+',required=True); p.add_argument('--db',default='preferences/labels.sqlite3'); p.add_argument('--port',type=int,default=8501); p.add_argument('--level',choices=LEVELS,default='concept'); p.add_argument('--mode',choices=['pair','quality'],default='pair'); a=p.parse_args(); serve(a.runs,a.db,a.port,a.level,a.mode)
