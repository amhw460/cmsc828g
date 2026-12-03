"""Copy passing ParityBench implementations and plot their measured coverage.

Usage: python src/segment_passed.py --project /path/to/pytorch-cost-model --output /path/to/new/output
Requires numpy and matplotlib. Reads existing source/results without running models.
"""
from __future__ import annotations
import argparse
import base64
import collections
import csv
import hashlib
import html
import json
import shutil
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from _corpus_shapes import literal_shapes

BLUE, TEAL, GRAY, ORANGE = "#3463A0", "#008582", "#C9D2DC", "#CE7B32"
STYLES = ["Conditional in forward", "Loop in forward", "Gating", "Masked / causal attention",
          "Local / window attention", "Linear / recurrent attention", "Grouped / multi-query attention"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def csv_file(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def count(rows, field):
    return collections.Counter(v for r in rows for v in (r[field] if isinstance(r[field], list) else [r[field]]))


def compare(before, passed, field):
    all_counts, pass_counts = count(before, field), count(passed, field)
    return [{"label": label, "original": n, "passed": pass_counts[label], "flagged": n-pass_counts[label],
             "retention_percent": 100*pass_counts[label]/n, "passed_share_percent": 100*pass_counts[label]/len(passed)}
            for label, n in all_counts.most_common()]


def horizontal(ax, pairs, title, xlabel, color=BLUE):
    pairs = sorted(pairs, key=lambda x: x[1])
    bars = ax.barh([x[0] for x in pairs], [x[1] for x in pairs], height=.66, color=color)
    ax.bar_label(bars, labels=[f"{n:,}" for _, n in pairs], padding=5, fontsize=10)
    ax.set(title=title, xlabel=xlabel, xlim=(0, max(n for _, n in pairs)*1.2))
    ax.grid(axis="x", color="#E6ECF1"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))


def charts(report, summary):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
                         "axes.titleweight": "bold", "text.color": "#1C3048", "figure.facecolor": "white", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(17.3, 12), layout="constrained")
    ax = axes[0, 0]
    bins = summary["loc_bins"]
    bars = ax.bar([b["range"] for b in bins], [b["passed"] for b in bins], width=.68, color=BLUE)
    ax.bar_label(bars, labels=[f"{b['passed']:,}\n{100*b['passed']/summary['passed']:.1f}%" for b in bins], padding=5, fontsize=10)
    ax.set_ylim(0, max(b["passed"] for b in bins)*1.25)
    ax.set(title=f"Program size · median {summary['median_code_lines']:g} code lines", xlabel="Code lines including imports and local helpers", ylabel="Passing programs")
    ax.text(.97,.96,f"Middle 50%: {summary['p25_code_lines']:g}–{summary['p75_code_lines']:g} lines\nRange: {summary['min_code_lines']}–{summary['max_code_lines']}",transform=ax.transAxes,ha="right",va="top",fontsize=10)
    ax.spines[["top", "right"]].set_visible(False); ax.set_axisbelow(True); ax.grid(axis="y", color="#E6ECF1")
    horizontal(axes[0,1],[(r["label"],r["passed"]) for r in summary["families"]],
               "Primary source labels · heuristic", "Passing programs · one label per program")
    horizontal(axes[1,0],[("Other module / uncertain role" if r["label"]=="Other module" else r["label"],r["passed"]) for r in summary["roles"]],
               "Component roles · heuristic", "Passing programs · one role per program", color=TEAL)
    ax=axes[1,1]
    families=summary["families"][::-1]
    bars=ax.barh([r["label"] for r in families],[r["retention_percent"] for r in families],color=TEAL,height=.66)
    ax.bar_label(bars,labels=[f"{r['retention_percent']:.1f}%  ({r['passed']:,}/{r['original']:,})" for r in families],padding=5,fontsize=9)
    ax.set(title="Retention by source label",xlabel="Percent of original-input programs that passed",xlim=(0,138),xticks=[0,25,50,75,100])
    ax.xaxis.set_major_formatter(ticker.PercentFormatter())
    ax.axvline(100,color="#D9E0E8",lw=1);ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="x",color="#E6ECF1");ax.set_axisbelow(True)
    fig.suptitle(f"ParityBench passing set · {summary['passed']:,} / {summary['original']:,} programs ({summary['pass_percent']:.1f}%)",fontsize=21,fontweight="bold")
    fig.supxlabel("Full-graph Inductor compilation + execution · PyTorch 2.0.1 / Triton 2.0.0 · A100 MIG 5 GB\nSource labels are heuristic. These results do not establish output correctness or performance.",fontsize=10)
    fig.savefig(report/"passed-overview.png",dpi=150,bbox_inches="tight")
    fig.savefig(report/"passed-overview.svg",bbox_inches="tight");plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(17,6.1),layout="constrained")
    style_map={r["label"]:r for r in summary["styles"]}
    y=np.arange(len(STYLES))
    ax=axes[0]
    ax.barh(y+.18,[style_map.get(s,{}).get("original",0) for s in STYLES],height=.32,color=GRAY,label="Original inputs (8,568)")
    bars=ax.barh(y-.18,[style_map.get(s,{}).get("passed",0) for s in STYLES],height=.32,color=TEAL,label="Passed (7,474)")
    ax.bar_label(bars,padding=4,fontsize=10)
    ax.set(yticks=y,yticklabels=STYLES,title="Implementation styles · heuristic, overlapping",xlabel="Programs with source-level evidence")
    ax.invert_yaxis();ax.set_xlim(0,3100);ax.legend(frameon=False,loc="lower right")
    ax.spines[["top","right"]].set_visible(False);ax.grid(axis="x",color="#E6ECF1");ax.set_axisbelow(True)
    shapes=summary["input_shapes"]["most_common"][:8]
    horizontal(axes[1],[(str(r["shape"]),r["count"]) for r in shapes],
               "Most common original input shapes in passing set", "Explicit tensor occurrences · multiple per program", color=ORANGE)
    fig.suptitle("Implementation styles and original input coverage",fontsize=19,fontweight="bold")
    fig.supxlabel(f"Literal tensor shapes found in {summary['input_shapes']['programs_with_literal_shapes']:,} passing recipes; inspected statically, without rerunning models.\nStyles and shape occurrences overlap. Zero detected matches is not proof that an architecture is absent.",fontsize=10)
    fig.savefig(report/"passed-styles-inputs.png",dpi=150,bbox_inches="tight")
    fig.savefig(report/"passed-styles-inputs.svg",bbox_inches="tight");plt.close(fig)


def report_html(report, passed, summary):
    data=[{"id":r["id"],"symbol":r["symbol"],"family":r["primary_family"],"role":r["kind"],"loc":r["code_lines"],
           "url":r["url"],"path":r["path"],"program_file":"../../data/paritybench-passed/"+r["program_file"],
           "recipes":r["input_spec_expressions"][:2]} for r in passed]
    family_rows="".join("<tr>"+"".join(f"<td>{html.escape(str(x))}</td>" for x in [r["label"],f"{r['passed']:,}",f"{r['original']:,}",f"{r['retention_percent']:.1f}%"])+"</tr>" for r in summary["families"])
    overview=base64.b64encode((report/"passed-overview.png").read_bytes()).decode()
    styles=base64.b64encode((report/"passed-styles-inputs.png").read_bytes()).decode()
    page=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ParityBench passing set</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f8fb;color:#1c3048;font:16px/1.55 system-ui,-apple-system,sans-serif}main{max-width:1390px;margin:auto;padding:36px 28px}h1{font-size:36px;letter-spacing:-1px;margin:8px 0}h2{font-size:23px;margin:0 0 12px}.muted{font-size:14px;color:#526275}section{background:#fff;border:1px solid #dfe7ee;border-radius:12px;padding:24px;margin:22px 0}img{display:block;width:100%}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:10px 12px;text-align:left;vertical-align:top;border-bottom:1px solid #dfe7ee}th{font-size:12px;text-transform:uppercase;color:#526275}.controls{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}input,select,button{font:inherit;padding:8px 10px;border:1px solid #bdcbd8;border-radius:7px;background:#fff}input[type=search]{width:260px}input[type=number]{width:100px}.controls label{font-size:13px;color:#526275}.controls input,.controls select{display:block}a,summary{color:#3463a0}summary{cursor:pointer}pre{background:#f5f8fb;padding:12px;font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere}.wide{overflow:auto}.pager{display:flex;gap:12px;align-items:center;margin:15px 0}button{cursor:pointer}button:disabled{opacity:.4}.note{border-left:4px solid #008582;padding:12px 16px;background:#eff8f7}.file{font-size:12px;overflow-wrap:anywhere}@media(max-width:700px){main{padding:22px 12px}h1{font-size:29px}section{padding:15px}table{min-width:650px}}
</style><main><p class="muted">Compiler compatibility screen · 2 December 2026</p><h1>ParityBench passing programs</h1>
<p><strong>__PASSED__ programs</strong> passed out of __ORIGINAL__ checked (__PERCENT__%). The passing set contains __FILES__ ParityBench source files; median size is <strong>__MEDIAN__ code lines</strong>, with the middle 50% spanning __P25__–__P75__ lines.</p>
<p class="note">Passed means the original recipe executed eagerly and then completed full-graph Inductor compilation and execution in eval / forward-only / no-grad mode. This is compatibility evidence for the recorded environment; output correctness and kernel runtime labels have not been measured.</p>
<section><h2>Sizes, source families, roles, and retention</h2><img src="data:image/png;base64,__OVERVIEW__" alt="Passing program sizes and coverage, with retention compared against all original-input entries."><p class="muted">Source family and role labels are inherited heuristics from code, symbols, and paths, not verified architecture annotations. Other module means an uncertain role and can include complete models. LOC includes imports and local helpers, excluding blank lines, comments, docstrings, and the generated PROGRAM alias.</p></section>
<section><h2>What changed after the compilation screen?</h2><div class="wide"><table><thead><tr><th>Source label (heuristic)</th><th>Passed</th><th>Original</th><th>Retention</th></tr></thead><tbody>__FAMILIES__</tbody></table></div><p class="muted">The strongest label-level drop is recurrent/state-space: 64 of 182 retained (35.2%). Specialized attention coverage remains sparse. These are measured selection effects, not explanations of why individual programs failed.</p></section>
<section><h2>Styles and original input sizes</h2><img src="data:image/png;base64,__STYLES__" alt="Source-level style counts before and after compilation checks, and common passing input shapes."><p class="muted">__FOUR__% of passing programs have explicit input shapes whose dimensions are all 4. Shapes are read from the original forward-input recipes; counts exclude model parameters and intermediate tensors.</p></section>
<section><h2>Explore the passing set</h2><p class="muted">Filters affect the table and its match count/median; charts summarize the entire passing set. Each entry links to its original source and unchanged extracted implementation.</p><div class="controls"><label>Symbol, path or recipe<input type="search" id="query" placeholder="attention, ResNet, norm…"></label><label>Source label<select id="family"><option value="">All labels</option></select></label><label>Role<select id="role"><option value="">All roles</option></select></label><label>Minimum LOC<input type="number" id="min" min="0" value="0"></label><label>Maximum LOC<input type="number" id="max" min="0" placeholder="Any"></label></div><p id="matches" aria-live="polite"></p><div class="wide"><table><thead><tr><th>Implementation</th><th>Source label / role</th><th>Code lines</th><th>Original recipes</th></tr></thead><tbody id="results"></tbody></table></div><div class="pager"><button id="previous">Previous</button><span id="page"></span><button id="next">Next</button></div></section>
<section><h2>Environment and data files</h2><p>PyTorch 2.0.1 · Triton 2.0.0 · Python 3.10.10 · CUDA build 12.3 · NVIDIA A100 MIG 1g.5gb. Full-graph capture required; eager fallback disabled. Each program was isolated in its own process.</p><p><a href="../../data/paritybench-passed/manifest.jsonl">Passing manifest</a> · <a href="../../data/paritybench-passed/catalog.csv">Catalog CSV</a> · <a href="../../data/paritybench-passed/compilation_results.jsonl">Passing compilation records</a> · <a href="summary.json">Statistics JSON</a></p><p class="muted">Source files and input expressions are copied unchanged. The selected directory is one unsplit corpus. Original flagged entries remain in the source dataset. Local data links work within the unpacked project bundle; charts, filters, recipe text and original source links work standalone.</p></section></main>
<script type="application/json" id="data">__DATA__</script><script>
const rows=JSON.parse(document.getElementById('data').textContent),get=id=>document.getElementById(id);const q=get('query'),family=get('family'),role=get('role'),minimum=get('min'),maximum=get('max');let page=0;const size=50;
for(const [el,key] of [[family,'family'],[role,'role']])for(const v of [...new Set(rows.map(r=>r[key]))].sort()){const o=document.createElement('option');o.value=v;o.textContent=v;el.append(o)}
function link(text,url){const a=document.createElement('a');a.textContent=text;a.href=url;a.target='_blank';a.rel='noopener';return a}
function render(reset=false){if(reset)page=0;const query=q.value.toLowerCase();const matches=rows.filter(r=>(!family.value||r.family===family.value)&&(!role.value||r.role===role.value)&&r.loc>=Number(minimum.value||0)&&(!maximum.value||r.loc<=Number(maximum.value))&&(!query||(r.symbol+' '+r.path+' '+r.recipes.join(' ')).toLowerCase().includes(query)));const values=matches.map(r=>r.loc).sort((a,b)=>a-b),mid=Math.floor(values.length/2);const median=values.length?(values.length%2?values[mid]:(values[mid-1]+values[mid])/2):null;get('matches').textContent=matches.length.toLocaleString()+' programs'+(median===null?'':' · median '+median+' code lines');page=Math.max(0,Math.min(page,Math.ceil(matches.length/size)-1));const body=get('results');body.replaceChildren();for(const r of matches.slice(page*size,(page+1)*size)){const tr=document.createElement('tr');let td=document.createElement('td');td.append(link(r.symbol,r.url));const path=document.createElement('div');path.className='file';path.textContent=r.path;td.append(path,link('Extracted code',r.program_file));tr.append(td);td=document.createElement('td');td.textContent=r.family;const role=document.createElement('div');role.className='muted';role.textContent=r.role;td.append(role);tr.append(td);td=document.createElement('td');td.textContent=r.loc;tr.append(td);td=document.createElement('td');const d=document.createElement('details'),s=document.createElement('summary');s.textContent='Constructor and forward inputs';d.append(s);for(const expr of r.recipes){const pre=document.createElement('pre');pre.textContent=expr;d.append(pre)}td.append(d);tr.append(td);body.append(tr)}get('page').textContent=matches.length?'Page '+(page+1)+' of '+Math.ceil(matches.length/size):'No matches';get('previous').disabled=page===0;get('next').disabled=(page+1)*size>=matches.length}
for(const el of [q,minimum,maximum])el.addEventListener('input',()=>render(true));for(const el of [family,role])el.addEventListener('change',()=>render(true));get('previous').addEventListener('click',()=>{page--;render()});get('next').addEventListener('click',()=>{page++;render()});render();
</script></html>'''
    replacements={"PASSED":f"{summary['passed']:,}","ORIGINAL":f"{summary['original']:,}","PERCENT":f"{summary['pass_percent']:.1f}",
                  "FILES":f"{summary['source_files']:,}","MEDIAN":f"{summary['median_code_lines']:g}","P25":f"{summary['p25_code_lines']:g}","P75":f"{summary['p75_code_lines']:g}",
                  "FOUR":f"{summary['input_shapes']['all_explicit_dimensions_4_percent']:.1f}","OVERVIEW":overview,"STYLES":styles,"FAMILIES":family_rows,
                  "DATA":json.dumps(data,separators=(",",":")).replace("<","\\u003c")}
    for key,value in replacements.items():page=page.replace("__"+key+"__",value)
    (report/"passed-report.html").write_text(page,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True,help="Fresh project delta, containing data/, results/ and src/")
    args=parser.parse_args();project=args.project.expanduser().resolve();out=args.output.expanduser().resolve()
    source=project/"data/paritybench";checks=project/"results/compilation"
    target=out/"data/paritybench-passed";report=out/"results/paritybench-passed"
    if target.exists() or report.exists():parser.error("Output selection/report already exists; use a fresh output")
    rows=read_jsonl(source/"manifest.jsonl");records=read_jsonl(checks/"results.jsonl")
    lookup={r["id"]:r for r in records};ids={r["id"] for r in rows}
    if len(ids)!=len(rows) or set(lookup)!=ids:raise ValueError("Source/result identities are incomplete or inconsistent")
    config=json.loads((checks/"config.json").read_text());run_summary=json.loads((checks/"summary.json").read_text())
    if config["manifest_sha256"]!=sha(source/"manifest.jsonl"):raise ValueError("Run manifest hash mismatch")
    if config["checker_sha256"]!=sha(project/"src/check_compilation.py"):raise ValueError("Checker hash mismatch")
    statuses=collections.Counter(r["status"] for r in lookup.values())
    if dict(statuses)!=run_summary["status_counts"]:raise ValueError("Summary and result counts disagree")
    passed=[r for r in rows if lookup[r["id"]]["status"]=="passed"]
    target.mkdir(parents=True);report.mkdir(parents=True)
    for r in passed:
        original=(source/r["program_file"]).resolve()
        if not original.is_relative_to(source) or sha(original)!=r["file_sha256"]:raise ValueError("Source integrity check failed: "+r["id"])
        destination=target/r["program_file"];destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(original,destination)
    jsonl(target/"manifest.jsonl",passed);jsonl(target/"compilation_results.jsonl",[lookup[r["id"]] for r in passed])
    shutil.copyfile(checks/"config.json",target/"compilation_config.json")
    shutil.copyfile(project/"src/_input_helpers.py",target/"_input_helpers.py")
    csv_file(target/"catalog.csv",passed,["id","symbol","path","primary_family","kind","code_lines","root_code_lines","program_file","url"])
    loc=[r["code_lines"] for r in passed];bounds=[0,10,20,30,50,100,200,float('inf')]
    bins=[{"range":label,"passed":sum(bounds[i]<=v<bounds[i+1] for v in loc)} for i,label in enumerate(["<10","10–19","20–29","30–49","50–99","100–199","200+"])]
    shape_counts=collections.Counter();shaped=four=0
    for r in passed:
        shapes,_,_=literal_shapes(r["input_spec_expressions"][1]);shape_counts.update(shapes)
        shaped+=bool(shapes);four+=bool(shapes) and all(s and all(d==4 for d in s) for s in shapes)
    summary={"original":len(rows),"passed":len(passed),"flagged":len(rows)-len(passed),"pass_percent":100*len(passed)/len(rows),
             "source_files":len({r["path"] for r in passed}),"median_code_lines":statistics.median(loc),"p25_code_lines":float(np.percentile(loc,25)),"p75_code_lines":float(np.percentile(loc,75)),
             "min_code_lines":min(loc),"max_code_lines":max(loc),"loc_bins":bins,"families":compare(rows,passed,"primary_family"),"roles":compare(rows,passed,"kind"),"styles":compare(rows,passed,"styles"),
             "input_shapes":{"programs_with_literal_shapes":shaped,"all_explicit_dimensions_4_programs":four,"all_explicit_dimensions_4_percent":100*four/len(passed),"most_common":[{"shape":list(s),"count":n} for s,n in shape_counts.most_common()]},
             "source_manifest_sha256":sha(source/"manifest.jsonl"),"source_results_sha256":sha(checks/"results.jsonl"),"selected_manifest_sha256":sha(target/"manifest.jsonl"),
             "environment":config["environment"],"fullgraph":config["fullgraph"],"mode":config["mode"],"source_modified":False,"input_recipes_modified":False,"dataset_split_performed":False,
             "runtime_benchmarking_performed":False,"output_correctness_comparison_performed":False}
    for name,key in [("families","families"),("roles","roles"),("styles","styles")]:csv_file(report/(name+".csv"),summary[key],["label","original","passed","flagged","retention_percent","passed_share_percent"])
    csv_file(report/"loc-distribution.csv",bins,["range","passed"])
    (report/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (target/"selection.json").write_text(json.dumps({k:summary[k] for k in ["original","passed","source_manifest_sha256","source_results_sha256","selected_manifest_sha256","environment","fullgraph","mode"]},indent=2)+"\n")
    charts(report,summary);report_html(report,passed,summary)
    (target/"README.md").write_text("# Passing ParityBench subset\n\n"+f"{len(passed):,} unchanged implementations selected by final status=passed from {len(rows):,} checked programs. manifest.jsonl preserves all original metadata and input recipe strings. compilation_results.jsonl preserves the passing result records; compilation_config.json is the exact original run configuration, whose manifest hash refers to the original full inventory. selection.json links the original inputs, results and selected manifest by SHA256.\n\n"+"The original input_status metadata predates the compilation check; the passing records provide the newer execution evidence. _input_helpers.py preserves the original recipe helpers. This is one unsplit source corpus. No source files or input expressions were rewritten, and flagged entries remain in the original corpus.\n\n"+"Passed means full-graph Inductor compilation and execution in the recorded eval/forward/no-grad environment. These are not correctness comparisons, runtime labels, backward-pass checks, or cross-version/device guarantees.\n")
    (out/"PASSED_DATASET.md").write_text("# Passing dataset and coverage report\n\n"+"data/paritybench-passed/ contains implementations, original recipes/metadata, passing compilation records and provenance. results/paritybench-passed/passed-report.html is the standalone searchable report. CSV, PNG, SVG and JSON exports are beside it.\n\n"+"The original 8,568-program corpus and raw compilation results remain unchanged. No training/test split has been created.\n\n"+"Reproduce with numpy and matplotlib installed:\n\n```sh\npython src/segment_passed.py --project /path/to/pytorch-cost-model --output /path/to/fresh/output\n```\n")
    print(json.dumps({k:summary[k] for k in ["original","passed","source_files","median_code_lines","p25_code_lines","p75_code_lines","families","styles","input_shapes"]},indent=2))


if __name__=="__main__":main()
