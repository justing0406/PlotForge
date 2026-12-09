# AI-assisted implementation (ChatGPT); see ATTRIBUTION.md for student contributions.
import csv
import json
import tempfile
import unittest
from pathlib import Path
from plotforge import catalog51 as c

class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);root=Path(self.tmp.name);self.cmu=root/'cmu';self.ml=root/'ml';self.cmu.mkdir();self.ml.mkdir();self.path=root/'index.sqlite3'
        data=[('1','One','Psychological thriller','Thriller'),('2','Two','Thriller','Thriller'),('3','Three','Drama','Thriller'),('4','Four','Thriller','Thriller'),('5','Five','Psychological thriller','Thriller'),('6','Six','Crime','Crime|Thriller'),('7','Seven','Psychological thriller','Thriller'),('8','Eight','Psychological thriller','Thriller'),('9','Ambiguous','Psychological thriller','Thriller'),('10','Ambiguous','Psychological thriller','Thriller')]
        with (self.cmu/'movie.metadata.tsv').open('w') as f:
            for fid,title,g,_ in data:f.write('\t'.join([fid,'x',title,'2001','','','','',json.dumps({'g':g})])+'\n')
        with (self.cmu/'plot_summaries.txt').open('w') as f:
            for fid,*_ in data:f.write(fid+'\t'+('Distinct summary number '+fid+' ')*85+'\n')
        def write(name,header,rows):
            with (self.ml/name).open('w',newline='') as f:w=csv.writer(f);w.writerow(header);w.writerows(rows)
        write('movies.csv',['movieId','title','genres'],[(i,t+' (2001)',g) for i,t,_,g in data])
        write('ratings.csv',['userId','movieId','rating','timestamp'],[(u,i,2 if i=='5' else 4,0) for i,*_ in data for u in range(3)])
        write('tags.csv',['userId','movieId','tag','timestamp'],[(1,'2','Psychological Thriller',0),(2,'2','psychological thriller',0),(1,'3','psychological thriller',0),(1,'3','psychological thriller',1)])
        self.report=c.build(self.cmu,self.ml,self.path);self.catalog=c.Catalog(self.path)
    def test_join_and_rating_filter(self):
        self.assertEqual(self.report['matched'],8);self.assertEqual(self.report['indexed'],8)
        self.assertEqual({r['id'] for r in self.catalog.pool('psychological thriller',votes=2)},{'1','2','7','8'})
        self.assertEqual(self.catalog.pool('psychological thriller'),[])
    def test_genre_evidence(self):
        strict=self.catalog.pool('psychological thriller',votes=2);by={r['id']:r for r in strict}
        self.assertTrue(by['1']['match'].startswith('CMU genre'));self.assertTrue(by['2']['match'].startswith('MovieLens community tag'))
        broad=self.catalog.pool('psychological thriller','related',votes=2);self.assertIn('3',{r['id'] for r in broad});self.assertIn('4',{r['id'] for r in broad})
        self.assertEqual({r['id'] for r in self.catalog.pool('crime thriller',votes=2)},{'6'})
        self.assertFalse(self.catalog.pool('psychological horror',votes=2))
    def test_unique_and_seeded(self):
        pool=self.catalog.pool('psychological thriller',votes=2);a=c.sample(pool,4,2,51);self.assertEqual(a,c.sample(pool,4,2,51));self.assertEqual(len({tuple(sorted(p)) for p in a}),4);self.assertEqual(len(set(a[0]+a[1])),4)
        with self.assertRaises(ValueError):c.sample(pool,2,4,51)
    def test_provenance_excludes_raw_plot(self):
        f=self.catalog.get(['1'])[0];p=c.provenance(f,'CMU genre');self.assertNotIn('summary',p);self.assertEqual(p['context_words'],300);self.assertTrue(p['context_truncated']);self.assertEqual(len(c.excerpt(f).split()),300)
    def test_existing_index_guard(self):
        with self.assertRaises(ValueError):c.build(self.cmu,self.ml,self.path)
