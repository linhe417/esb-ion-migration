"""Read two named public dataset pages in isolated Chrome sessions."""
from pathlib import Path
import sys,json,re
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/vendor'))
from playwright.sync_api import sync_playwright
OUT=ROOT/'data/raw/source_access_20261106'

def safe_url(url):
    # Do not print query strings from redirects or temporary object-storage URLs.
    return url.split('?')[0].split('#')[0]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    pages=[('aissquare','https://www.aissquare.com/datasets/detail?pageType=datasets&name=Solid_State_Electrolyte&id=217'),
           ('liverpool','https://pcwww.liverpool.ac.uk/~msd30/lmds/LiIonDatabase.html')]
    if '--model-only' in sys.argv:
        pages=[('aissquare_model','https://www.aissquare.com/models/detail?pageType=models&name=SSE-VASP-dpa2&id=266')]
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless=True)
        context=browser.new_context(accept_downloads=False)
        for name,url in pages:
            page=context.new_page();metadata=[]
            def receive(response):
                try:
                    if not name.startswith('aissquare') or 'application/json' not in response.headers.get('content-type',''):return
                    raw=response.text()
                    if len(raw)<1000000 and ('Solid_State_Electrolyte' in raw or 'solid_state_electrolyte' in raw.lower() or 'SSE-VASP-dpa2' in raw):
                        metadata.append({'url_without_query':safe_url(response.url),'status':response.status,'body':json.loads(raw)})
                except Exception:pass
            page.on('response',receive)
            try:
                response=page.goto(url,wait_until='domcontentloaded',timeout=45000)
                page.wait_for_timeout(10000 if name.startswith('aissquare') else 1000)
                body=page.locator('body').inner_text()
                links=page.locator('a').evaluate_all('(els)=>els.map(x=>({text:x.innerText,url:x.href}))')
                (OUT/f'{name}_body.txt').write_text(body)
                (OUT/f'{name}_page.html').write_text(page.content())
                (OUT/f'{name}_links.json').write_text(json.dumps(links,ensure_ascii=False,indent=2))
                (OUT/f'{name}_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
                print(name,'HTTP',response.status if response else None,'TITLE',page.title(),flush=True)
                print(body[:11000],flush=True)
                print('links:',json.dumps([{'text':x['text'],'url_without_query':safe_url(x['url'])} for x in links if re.search('download|下载|readme|csv|tar|zip|electrolyte',x['text']+' '+x['url'],re.I)],ensure_ascii=False),flush=True)
                print('buttons:',page.get_by_role('button').all_text_contents(),flush=True)
                print('matching metadata responses:',len(metadata),flush=True)
            except Exception as e:print(name,type(e).__name__,str(e).split('https:')[0][:180],flush=True)
            page.close()
        browser.close()
if __name__=='__main__':main()
