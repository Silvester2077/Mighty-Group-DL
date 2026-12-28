"""Run from any directory with the private handoff. No training or dataset access."""
from pathlib import Path
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from predict import predict, probability, read_csv
from src.handover import compare, verify_bundle, MODELS, ART, PRIVATE, read
from src.forecast import forecasts, project


class Handover(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory(dir=PRIVATE)
        self.addCleanup(self.work.cleanup)
        self.src = Path(self.work.name)/'in.csv'
        self.dst = self.src.with_name('out.csv')

    def test_thresholds(self):
        cfg=verify_bundle()
        for r in forecasts().itertuples():
            self.assertEqual(r.threshold,cfg[r.model])
        self.assertLess(sum(f.stat().st_size for f in MODELS.iterdir()),50_000_000)

    def test_forecast(self):
        df=forecasts().set_index(['model','subset'])
        for key,n,tp,fp in [('url_cnn',34963,14777,6),('log_rnn',22500,659,13)]:
            r=df.loc[(key,'all')]
            self.assertAlmostEqual(r.alerts_10k,10000*(tp+fp)/n)
            self.assertAlmostEqual(r.false_10k,10000*fp/n)
        self.assertEqual(project(0,1,.25),(2500,2500))
        self.assertEqual(project(1,.5,.25),(5000,0))
        with self.assertRaises(ValueError):
            project(1.1,1,0)

    def test_original_records(self):
        for key in ('url','events'):
            self.assertEqual(compare(key)['decision_errors'],0)

    def test_independent_cli(self):
        for src,out in [('redteam_urls','redteam_scored'),('hdfs_20','hdfs_20_scored')]:
            subprocess.run([sys.executable,str(ROOT/'predict.py'),'--input',str(ROOT/(src+'.csv')),
                            '--output',str(self.dst)],cwd=self.src.parent,check=True,capture_output=True)
            a,x=read_csv(self.dst)
            b,y=read_csv(ROOT/(out+'.csv'))
            self.assertEqual(a,b)
            self.assertEqual(len(x),len(y))
            for one,two in zip(x,y,strict=True):
                self.assertEqual(one[:-2]+one[-1:],two[:-2]+two[-1:])
                self.assertAlmostEqual(float(one[-2]),float(two[-2]),delta=1e-6)

    def test_validation_and_atomicity(self):
        for text in ['x\n1','url,events\nx,E5','url,score\nx,0','events,alert\nE5,0',
                     'url,url\nx,y','url\n','url\n  ','url\nx,y','events\n"unterminated']:
            self.src.write_text(text)
            self.dst.write_text('unchanged')
            with self.assertRaises((ValueError,csv.Error)):
                predict(self.src,self.dst)
            self.assertEqual(self.dst.read_text(),'unchanged')
            self.assertEqual(self.src.read_text(),text)
        with self.assertRaises(ValueError):
            predict(self.src,self.src)

    def test_bad_resources(self):
        self.src.write_text('events\nE5\n')
        with self.assertRaises(FileNotFoundError):
            predict(self.src,self.dst,self.src.parent)
        cfg = self.src.parent/'thresholds.json'
        cfg.write_text('{}')
        with self.assertRaises(ValueError):
            predict(self.src,self.dst,self.src.parent)
        cfg.write_text(json.dumps(verify_bundle()))
        with self.assertRaises(FileNotFoundError):
            predict(self.src,self.dst,self.src.parent)

    def test_bounds(self):
        for value in [float('nan'),float('inf'),-.01,1.01,True,'0.3']:
            with self.assertRaises(ValueError):
                probability(value,'score')
        # Unit test of the decision rule only. No simulated output enters the experiment.
        t=verify_bundle()['log_rnn']
        self.src.write_text('events\nE5\n')
        with patch('predict.load_scorer',return_value=lambda values,folder:[t]):
            predict(self.src,self.dst)
        self.assertEqual(read_csv(self.dst)[1][0][-1],'1')

    def test_mixed_lengths_and_unknowns(self):
        for kind,first,second in [('events','E5 E999','E11 '*300),('url','☃','z'*300)]:
            rows=[['0007',first,'a,b'],['0010',second,'q'],['0007',first,'a,b']]
            with self.src.open('w',encoding='utf-8-sig',newline='') as f:
                csv.writer(f).writerows([['id',kind,'extra'],*rows])
            predict(self.src,self.dst)
            result=read_csv(self.dst)[1]
            self.assertEqual([r[:-2] for r in result],rows)
            self.assertEqual(result[0],result[2])

    def test_brief(self):
        words=(ROOT/'04_report/ciso_brief.md').read_text(encoding='utf8').split()
        self.assertTrue(100<=len(words)<=150)


if __name__=='__main__':
    unittest.main(verbosity=2)
