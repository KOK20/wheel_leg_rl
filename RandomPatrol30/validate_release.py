from run30 import *
def main():
    spec=json.loads((HERE/'design.json').read_text(encoding='utf8'))
    rows=list(csv.DictReader((HERE/'run.csv').open(encoding='utf-8-sig')))
    assert len(rows)==600 and len(spec['scenes'])==30
    for m,count in [('lqr',118),('summit',195)]:
        assert sum(int(w['passed']) for w in rows if w['controller']==m)==count
        old=next(w for w in rows if int(w['map_id'])==25 and int(w['route'])==8 and w['controller']==m)
        result,_=evaluate((spec['scenes'][24],7,m))
        for k in ('reason','goals','passed','blocks'):
            assert str(result[k])==old[k],(m,k,result[k],old[k])
        print(m, result['reason'],result['elapsed_s'],'s',flush=True)
    print('PASS - 30 maps, 600 records, and paired replay.')
if __name__=='__main__':main()
