"""Public primary supplements/author-repository evidence for severe shared-error cases."""
from pathlib import Path
import concurrent.futures, json
from . import fetch_crystal_pilot_sources as fetcher

ROOT=Path(__file__).resolve().parents[1]

def main():
    fetcher.OUT=ROOT/'data/raw/failure_round3_primary'
    fetcher.OUT.mkdir(parents=True,exist_ok=True)
    dois=['10.1021/acs.chemmater.7b05139','10.1021/acs.chemmater.8b01504']
    records=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for doi,items in zip(dois,pool.map(fetcher.one,dois)):
            records.extend(items)
            print(doi,'public_files',sum('path' in r for r in items),'errors',sum('error' in r for r in items),flush=True)
    for key,url in [('saha_HAL','https://hal.science/hal-01778015/document'),
                    ('barium_primary','https://link.springer.com/article/10.1007/s11581-014-1261-6'),
                    ('muy_primary_repository','https://www.boa.unimib.it/handle/10281/348615')]:
        records.append(fetcher.fetch(url,key+'.html'))
    (fetcher.OUT/'manifest.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':main()
