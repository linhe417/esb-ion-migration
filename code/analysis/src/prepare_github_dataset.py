"""Build a narrowly scoped public dataset upload; never copy the whole workspace."""
from pathlib import Path
import json, hashlib, zipfile, shutil, base64, argparse, re
ROOT=Path(__file__).resolve().parents[1]

STAGE=ROOT/'github_dataset_upload'

def prepare():
    STAGE.mkdir(exist_ok=True)
    archive=ROOT/'releases/lithium_electrolytes_unified_v1_20261105.zip'
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            rel=Path(member.filename).relative_to('ionic_conductivity_discovery')
            if not member.is_dir() and not rel.is_absolute() and '..' not in rel.parts:
                target=STAGE/rel;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(z.read(member))
    # These historical interface snapshots and host-specific metadata are not
    # required to reuse/rebuild the data; retain the public access-status text.
    for name in ['data/raw/unified_sources/ddse_browser.html','data/processed/unified/environment.json']:
        (STAGE/name).unlink(missing_ok=True)
    readme='''# Lithium solid-electrolyte conductivity dataset

公开实验数据的可追溯整合与清洗版本，2026-11-05。**五库全量尚未齐全；本项目尚未证实新物理规律。**

| 来源 | 主表来源记录 | 状态 |
|---|---:|---|
| OBELiX | 599 | 完整公开原表 |
| Liverpool LiIon | 820 | 完整官网表，含2024年修订 |
| McHaffie / Caltech | 571 | 完整公开原表 |
| Laskowski | 1,345 | 未核实二手转录；论文报告1,346条 |
| DDSE / DigBat | 0 | 官网限制公众整库复制，未获取 |

主表合计 **3,335条来源记录**，清洗子集 **1,878条精确数值记录**，室温候选 **1,393条**，实际CIF **321个**。来源之间存在重叠，记录数不等于独立样品数；同组成也不等于同一晶相或同一样品。

## 数据下载与浏览

- [完整来源主表 CSV](data/processed/unified/measurement_records.csv)
- [清洗后精确数值 CSV](data/processed/unified/clean_numeric_records.csv)
- [室温候选 CSV](data/processed/unified/reported_rt_candidates.csv)
- [Excel 工作簿](data/processed/unified/unified_electrolytes.xlsx)
- [321个CIF及其清单](data/processed/unified/structures/)
- [字段字典](data/processed/unified/data_dictionary.csv)
- [来源、许可和SHA256](data/processed/unified/source_manifest.json)
- [逐条清洗日志](data/processed/unified/cleaning_log.csv)
- [跨库候选对应](data/processed/unified/cross_source_links.csv)
- [完整数据说明](data/processed/unified/数据集说明.md)
- [已知问题与使用边界](KNOWN_ISSUES.md)

主标签统一为S/cm；37条OBELiX删失界限与52条Laskowski转录界限均保留，未当作精确回归值。室温候选含来源仅声明RT的记录，温度、bulk/total、直接测量/外推等条件仍可能未知。公开CIF含坐标扰动。Laskowski未核实转录不会进入默认精确清洗子集。

## 离线复现

```bash
python3 -m pip install numpy pandas lxml openpyxl
python3 run_unified_dataset.py
python3 -m unittest discover -s tests -p test_unified_dataset.py -v
```

所需原始文件随仓库保存；复现不需要DDSE账号、ICSD访问、付费API、GPU或新的DFT计算。后续模型应使用`leakage_group_id`分组，避免共享组成或文献造成信息泄漏。

## 来源与使用条款

请阅读[DATA_LICENSES.md](DATA_LICENSES.md)。各数据源保留自身许可；本仓库不为整个混合集统一授予CC0或商业使用许可。

- OBELiX：[原仓库](https://github.com/NRC-Mila/OBELiX)，DOI [10.1039/D5DD00441A](https://doi.org/10.1039/D5DD00441A)，CC-BY-4.0。
- Liverpool：[官方完整表](https://pcwww.liverpool.ac.uk/~msd30/lmds/LiIonDatabase.html)，DOI [10.1038/s41524-022-00951-z](https://doi.org/10.1038/s41524-022-00951-z)。按官网要求引用University of Liverpool；商业使用需向该大学取得许可。
- McHaffie：[CaltechDATA](https://data.caltech.edu/records/23mvv-6gk43)，DOI [10.1039/D5DD00052A](https://doi.org/10.1039/D5DD00052A)，数据集CC0-1.0。
- Laskowski：DOI [10.1039/D2EE03499A](https://doi.org/10.1039/D2EE03499A)。本版采用OBELiX仓库附带转录，标记为未核实；未取得完整原始SI。
- DDSE：[官方平台](https://www.digbat.org/)。本仓库仅保留其获取状态，未收录整库数据。

此版本用于可追溯的数据整理和探索分析，尚未完成逐条原文复核，不构成已确认的新科学发现。
'''
    (STAGE/'README.md').write_text(readme)
    (STAGE/'DATA_LICENSES.md').write_text('''# Source-specific data terms

This repository is an integration of separately licensed third-party sources. The publisher of this integration does not claim ownership of the original data or grant permissions beyond the original terms.

## OBELiX and bundled secondary transcriptions

CC-BY-4.0. Preserve attribution to the original authors and cite DOI 10.1039/D5DD00441A and https://github.com/NRC-Mila/OBELiX. The original license is retained at `data/raw/obelix/LICENSE.txt`. The pinned upstream commit is `4eaac889809dd489e3bae468c45d5c0e02b9147a`. Released CIFs include perturbed coordinates and do not grant access to the ICSD database.

The Laskowski CSV in this release is a damaged secondary transcription distributed in that repository. Its provenance and uncertainty are retained; this is not a verified reissue of the complete original publisher SI. Cite the underlying Laskowski paper, DOI 10.1039/D2EE03499A. No additional rights to the original SI are asserted.

## Liverpool Ionics Dataset

The official University of Liverpool page states:

> Where a user wishes to use this Database for the purposes of any extraction or re-utilisation for commercial use, then such use may only be granted under licence by the University. To request such consent and the licence terms under which such consent is granted, please contact impactscience@liverpool.ac.uk and ipadmin@liverpool.ac.uk. Any use of the Database, whether for the purpose of illustration for teaching or academic research or under a commercial licence, should include an appropriate citation to acknowledge the source of the Database as the University of Liverpool.

Source: https://pcwww.liverpool.ac.uk/~msd30/lmds/LiIonDatabase.html (snapshot retained at `data/raw/unified_sources/liion_original.html`). Cite DOI 10.1038/s41524-022-00951-z. The integrated tables include Liverpool-derived rows and are not offered as unrestricted commercial-use data. Contact the University for commercial licensing questions.

## McHaffie / Caltech

The CaltechDATA record specifies CC0-1.0 for the experimental conductivity dataset: https://data.caltech.edu/records/23mvv-6gk43 (dataset DOI 10.22002/23mvv-6gk43). The saved metadata is at `data/raw/new_sources/caltech_record_metadata.json`. Cite the associated paper DOI 10.1039/D5DD00052A.

## DDSE / DigBat

No bulk conductivity dataset from this service is included. The saved public access-status text is evidence of availability, not a license for the underlying database.

## Integrated files and scripts

Per-row source attribution, original terms, raw values, and quality flags remain in the tables and source manifest. No single blanket open-data license is applied to the combined dataset. The accompanying original cleaning scripts have no separately selected software license in this release; do not infer one from an upstream data license.
''')
    (STAGE/'KNOWN_ISSUES.md').write_text('''# Known issues

- Laskowski: the 1,345 imported nonempty conductivity cells are from a damaged secondary transcription, not a primary-verified recovery of the reported 1,346 entries. These rows are excluded from the default primary-clean subset.
- DDSE: no bulk data obtained. The current public interface restricts bulk copy to collaborators.
- Source overlap: 3,335 source records are not 3,335 independent samples; use the cross-source candidate links and leakage groups.
- Room-temperature candidates: numeric temperature, bulk/total definition, synthesis, and direct-versus-extrapolated status are often incomplete.
- Released CIFs include coordinate perturbations. Structural matching is not independently verified for every record.
- Additional structural-field audit: OBELiX `r5y` has main composition `Li2CdCl4`, but `True Composition` is `Li1.6Cd8.0Cl32.0`. Their largest elemental atomic-fraction discrepancy is about0.247. The source note says “composition corrected”, but the two fields still disagree. The original fields and conductivity were preserved. Do not use this row to calculate cell-normalized atom volume or lithium density without resolving the discrepancy; see `data/processed/unified/structural_metadata_review.csv`. Its main composition-conductivity record is not silently deleted.

No new transport law or physical mechanism has been established by this dataset integration.
''')
    import csv
    issue=STAGE/'data/processed/unified/structural_metadata_review.csv'
    with issue.open('w',newline='') as handle:
        w=csv.writer(handle)
        w.writerow(['record_id','main_formula','true_composition_raw','max_element_fraction_discrepancy','structural_usage_status'])
        w.writerow(['obelix:r5y','Li2CdCl4','Li1.6Cd8.0Cl32.0',0.24725274725274723,'exclude_cell_normalized_factors_pending_source_review'])
    (STAGE/'.gitignore').write_text('''__pycache__/
*.py[cod]
.DS_Store
.venv/
experiments/vendor/
.env
.env.*
*.pem
*.key
github_dataset_upload/
releases/
''')
    # Exact file inventory is the upload boundary. Never add unlisted workspace files.
    inventory=[]
    for p in sorted(STAGE.rglob('*')):
        if not p.is_file():continue
        if '__pycache__' in p.parts or '.git' in p.parts or p.suffix in {'.pyc','.pyo'} or p.name=='.DS_Store':continue
        rel=str(p.relative_to(STAGE));data=p.read_bytes()
        if p.suffix not in {'.xlsx','.zip','.png'}:
            text=data.decode('utf-8')
            if '/Users/mac/' in text or re.search(r'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|-----BEGIN .*PRIVATE KEY-----',text):
                raise RuntimeError('Private path or credential-like content in '+rel)
        git_sha=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        inventory.append({'path':rel,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
                          'git_blob_sha':git_sha,'encoding':'base64' if p.suffix in {'.xlsx','.zip','.png'} else 'utf-8'})
    (ROOT/'experiments/github_upload_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2))
    print(json.dumps({'files':len(inventory),'total_bytes':sum(x['bytes'] for x in inventory),'stage':str(STAGE),'largest':sorted(inventory,key=lambda x:x['bytes'],reverse=True)[:5]},ensure_ascii=False))

def export(path,offset,size):
    target=(STAGE/path).resolve()
    if not target.is_relative_to(STAGE.resolve()):raise ValueError('outside staging')
    data=target.read_bytes()
    content=base64.b64encode(data).decode() if target.suffix in {'.xlsx','.zip','.png'} else data.decode('utf-8')
    chunk=content[offset:offset+size]
    print(json.dumps({'path':path,'offset':offset,'content':chunk,'total_chars':len(content)},ensure_ascii=False))

def export_bundle(offset,size):
    inventory=json.loads((ROOT/'experiments/github_upload_inventory.json').read_text())
    files={x['path']:(STAGE/x['path']).read_bytes().decode('utf-8') for x in inventory if x['encoding']=='utf-8' and x['bytes']<=100000}
    content=json.dumps(files,ensure_ascii=False)
    print(json.dumps({'path':'small_text_bundle','offset':offset,'content':content[offset:offset+size],'total_chars':len(content)},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--export');p.add_argument('--export-bundle',action='store_true');p.add_argument('--offset',type=int,default=0);p.add_argument('--size',type=int,default=80000)
    args=p.parse_args()
    if args.export_bundle:export_bundle(args.offset,args.size)
    elif args.export:export(args.export,args.offset,args.size)
    else:prepare()
