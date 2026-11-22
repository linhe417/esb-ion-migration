"""Stage a targeted correction to the already-authorized GitHub data repository."""
from pathlib import Path
import json,shutil,hashlib,re
ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/'github_dataset_upload'

def run():
    invfile=ROOT/'experiments/github_upload_inventory.json'
    previous=json.loads(invfile.read_text());allowed={x['path'] for x in previous}
    for rel in sorted(allowed):
        src=ROOT/rel
        if rel.startswith('data/processed/unified/') and src.is_file() and not rel.endswith('structural_metadata_review.csv'):
            shutil.copy2(src,STAGE/rel)
    extras=['src/unify_datasets.py','tests/test_unified_dataset.py','src/audit_effective_dataset.py',
            'tests/test_effective_coverage.py','reports/effective_dataset_coverage.md',
            'data/processed/new_sources/balzat2026_linked_experiments.csv',
            'data/processed/primary_source_annotations.csv']
    extras += [str(p.relative_to(ROOT)) for p in (ROOT/'data/processed/effective_coverage').glob('*') if p.is_file()]
    for rel in extras:
        target=STAGE/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,target);allowed.add(rel)
    readme=STAGE/'README.md'
    section='''

## 有效覆盖与独立性审计

清洗后1878条来源记录对应925种归一化组成；室温候选1393条对应799种组成。清洗集有260条CIF、233种组成，排除近似匹配后205条/194种组成，再排除按上游规则推定的坐标扰动后剩23条/23种保守结构候选，仍未逐条确认与测量样品严格对应。原始321个CIF仍完整保留。

核心表未系统提取合成温度/时间等工艺字段。另附32次Li7SiPS8实验的定量工艺补充（28次表格间无冲突、1种组成、1篇论文），以及1条人工核查的核心记录烧结条件。它们不是33份完整工艺SOP。该32次实验的组成与主表Li3.5Si0.5P0.5S4相同，不能算作跨组成新材料外测。当前没有预先封存、未参与探索的外部盲测集；218个室温防泄漏组仅用于内部验证。

本次修正统一管线对原表`close match=Yes`的识别错误，恢复全体61条、清洗后55条近似结构匹配标记；所有来源原值、电导率和组成去重数保持不变。

- [完整覆盖审计](reports/effective_dataset_coverage.md)
- [逐条结构证据](data/processed/effective_coverage/clean_structure_evidence.csv)
- [部分定量工艺清单](data/processed/effective_coverage/partial_quantitative_processing_inventory.csv)
- [补充实验的组成重叠](data/processed/effective_coverage/supplementary_composition_overlap.csv)

审计复现需要额外安装`scikit-learn`，然后运行`python3 -m src.audit_effective_dataset`。补充实验数据及论文出处见`data/processed/new_sources/balzat2026_linked_experiments.csv`，原始表格数据许可CC-BY-4.0；论文DOI为10.1002/anie.5778118。人工原文核查注释逐条保留来源DOI。
'''
    txt=readme.read_text()
    if '## 有效覆盖与独立性审计' not in txt:readme.write_text(txt+section)
    issues=STAGE/'KNOWN_ISSUES.md';txt=issues.read_text()
    if 'Original close-match flag parsing correction' not in txt:
        issues.write_text(txt+'\n## Original close-match flag parsing correction\n\nThe original table uses `Yes`; the previous unified adapter only recognized `true`. This has been corrected:61 CIF records in all data and55 in the primary-clean subset are approximate matches. Labels and raw source files are unchanged. See `reports/effective_dataset_coverage.md` for composition deduplication, conservative structure evidence, processing coverage and external-test limitations.\n')
    inventory=[]
    for rel in sorted(allowed):
        p=STAGE/rel;data=p.read_bytes()
        binary=p.suffix in {'.xlsx','.zip','.png'}
        if not binary:
            text=data.decode('utf-8')
            if '/Users/mac/' in text or re.search(r'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|-----BEGIN .*PRIVATE KEY-----',text):raise RuntimeError('Private content: '+rel)
        inventory.append({'path':rel,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
                          'git_blob_sha':hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(),
                          'encoding':'base64' if binary else 'utf-8'})
    invfile.write_text(json.dumps(inventory,ensure_ascii=False,indent=2))
    print(json.dumps({'files':len(inventory),'bytes':sum(x['bytes'] for x in inventory)},ensure_ascii=False))

if __name__=='__main__':run()
