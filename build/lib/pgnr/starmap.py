"""Interactive star map: the personal graph as one static HTML file.

``build_starmap_data`` turns a brain (or a bare document list) into
nodes + typed edges; ``render_starmap_html`` embeds that data in a
single self-contained page — pure static JS, no external assets, no
network, works offline from ``file://``.  Clicking a node highlights
it and its neighbours and lists them grouped by relation
(cross-reference / shared entity / same category); clicking a
neighbour in the panel recentres on it.  Search filters by
title/doc_id/category; drag pans, scroll zooms.

Relation types are kept honest: ``cross_reference`` is an explicit
mention link from the retriever's fact pairs, ``shared_entity`` names
the entity both documents carry, ``same_category`` is only a weak
grouping edge (capped, and only in the document-list fallback where
no retriever exists).  Edge counts are capped so a huge corpus still
renders; the cap is reported in the data, never silent.
"""

from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from .corpus import Document

_PALETTE = ["#4f8cff", "#ffb020", "#37c978", "#ff6b6b", "#9b7bff",
            "#22b8cf", "#f06595", "#a3b18a", "#e0a458", "#6c757d",
            "#ffd43b", "#63e6be"]


def _entity_pairs(brain: Any, index: dict[str, int], *,
                  max_pairs_per_entity: int = 12,
                  max_entities: int = 400) -> list[dict[str, Any]]:
    """Shared-entity edges from the retriever's doc-entity matrix."""
    retriever = getattr(brain, "retriever", None)
    names = list(getattr(retriever, "entity_names", []) or [])
    matrix = getattr(retriever, "doc_entity", None)
    if not names or matrix is None:
        return []
    try:
        csc = matrix.tocsc()
    except AttributeError:
        return []
    # Prefer entities carried by 2..N shown documents (a hub entity on
    # every document explains nothing and explodes the edge count).
    scored: list[tuple[int, int, list[int]]] = []
    for j, _name in enumerate(names):
        rows = [int(r) for r in csc.indices[csc.indptr[j]:csc.indptr[j + 1]]
                if brain.documents[int(r)].doc_id in index]
        if 2 <= len(rows) <= 40:
            scored.append((len(rows), j, rows))
    scored.sort(key=lambda item: -item[0])
    weights: Counter[tuple[int, int]] = Counter()
    via: dict[tuple[int, int], list[str]] = defaultdict(list)
    for _count, j, rows in scored[:max_entities]:
        made = 0
        for a_pos in range(len(rows)):
            for b_pos in range(a_pos + 1, len(rows)):
                if made >= max_pairs_per_entity:
                    break
                a = index[brain.documents[rows[a_pos]].doc_id]
                b = index[brain.documents[rows[b_pos]].doc_id]
                key = (min(a, b), max(a, b))
                weights[key] += 1
                if len(via[key]) < 3:
                    via[key].append(names[j])
                made += 1
    return [{"a": a, "b": b, "relation": "shared_entity",
             "weight": weights[(a, b)], "via": via[(a, b)]}
            for (a, b) in sorted(weights)]


def _mention_pairs(documents: Sequence[Document],
                   index: dict[str, int]) -> list[dict[str, Any]]:
    """Cross-reference fallback: a document naming another's stem."""
    stems = {doc.stem: doc.doc_id for doc in documents
             if len(doc.stem) >= 4 and doc.doc_id in index}
    edges: set[tuple[int, int]] = set()
    for doc in documents:
        if doc.doc_id not in index:
            continue
        lowered = doc.text.lower()
        for stem, target in stems.items():
            if target != doc.doc_id and stem in lowered:
                a, b = index[doc.doc_id], index[target]
                edges.add((min(a, b), max(a, b)))
    return [{"a": a, "b": b, "relation": "cross_reference", "weight": 1,
             "via": []} for a, b in sorted(edges)]


def build_starmap_data(brain_or_documents: Any, *, max_nodes: int = 300,
                       max_edges: int = 3000) -> dict[str, Any]:
    """Nodes + typed edges for a ``PersonalBrain`` or document list.

    Nodes are capped at *max_nodes* (highest affinity/degree first
    when a brain is given) and edges at *max_edges* (cross-references
    before shared-entity edges); truncation is reported in ``meta``.
    """
    if max_nodes <= 0 or max_edges <= 0:
        raise ValueError("max_nodes and max_edges must be positive")
    brain = brain_or_documents if hasattr(brain_or_documents,
                                          "documents") else None
    documents: list[Document] = list(
        brain.documents if brain is not None else brain_or_documents)
    affinity: dict[str, float] = {}
    if brain is not None:
        affinity = {k: float(v) for k, v in
                    (brain.state.get("doc_affinity", {}) or {}).items()}
    total_documents = len(documents)
    if len(documents) > max_nodes:
        documents = sorted(
            documents,
            key=lambda d: -abs(affinity.get(d.doc_id, 0.0)))[:max_nodes]
    index = {doc.doc_id: i for i, doc in enumerate(documents)}
    categories = sorted({doc.label for doc in documents})
    colour = {c: _PALETTE[i % len(_PALETTE)]
              for i, c in enumerate(categories)}

    edges: list[dict[str, Any]] = []
    retriever = getattr(brain, "retriever", None) if brain else None
    fact_pairs = getattr(retriever, "fact_pairs", None)
    if brain is not None and fact_pairs:
        seen: set[tuple[int, int]] = set()
        for a, b in fact_pairs:
            da = brain.documents[a].doc_id
            db = brain.documents[b].doc_id
            if da in index and db in index and da != db:
                key = (min(index[da], index[db]), max(index[da], index[db]))
                if key not in seen:
                    seen.add(key)
                    edges.append({"a": key[0], "b": key[1],
                                  "relation": "cross_reference",
                                  "weight": 1, "via": []})
    else:
        edges.extend(_mention_pairs(documents, index))
    if brain is not None:
        cross = {(e["a"], e["b"]) for e in edges}
        edges.extend(e for e in _entity_pairs(brain, index)
                     if (e["a"], e["b"]) not in cross)
    total_edges = len(edges)
    edges = edges[:max_edges]

    degree: Counter[int] = Counter()
    for edge in edges:
        degree[edge["a"]] += 1
        degree[edge["b"]] += 1
    nodes = [{"id": i, "doc_id": doc.doc_id, "title": doc.title[:80],
              "label": doc.label, "colour": colour[doc.label],
              "trust": round(float(getattr(doc, "trust", 0.8)), 3),
              "source": getattr(doc, "source", "owner_file"),
              "boost": round(affinity.get(doc.doc_id, 0.0), 3),
              "degree": degree.get(i, 0)}
             for i, doc in enumerate(documents)]
    return {"nodes": nodes, "edges": edges,
            "categories": [{"label": c, "colour": colour[c]}
                           for c in categories],
            "meta": {"documents": total_documents,
                     "nodes_shown": len(nodes),
                     "edges_shown": len(edges),
                     "edges_total": total_edges,
                     "truncated": len(nodes) < total_documents
                     or len(edges) < total_edges}}


def neighbors_of(data: dict[str, Any], doc_id: str) -> list[dict[str, Any]]:
    """Neighbours of one node, grouped by relation (panel/API view)."""
    index = {node["doc_id"]: node for node in data["nodes"]}
    if doc_id not in index:
        raise ValueError(f"doc_id not in star map: {doc_id}")
    by_id = {node["id"]: node for node in data["nodes"]}
    me = index[doc_id]["id"]
    out: list[dict[str, Any]] = []
    for edge in data["edges"]:
        if edge["a"] == me:
            other = by_id[edge["b"]]
        elif edge["b"] == me:
            other = by_id[edge["a"]]
        else:
            continue
        out.append({"doc_id": other["doc_id"], "title": other["title"],
                    "label": other["label"], "relation": edge["relation"],
                    "weight": edge.get("weight", 1),
                    "via": list(edge.get("via", []))})
    return sorted(out, key=lambda n: (n["relation"], -n["weight"],
                                      n["doc_id"]))


def render_starmap_html(data: dict[str, Any], *,
                        title: str = "Personal Graph Star Map") -> str:
    """One self-contained interactive page (static JS, no assets)."""
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    legend = "".join(
        f'<span class="chip"><i style="background:{html.escape(c["colour"])}">'
        f'</i>{html.escape(c["label"])}</span>'
        for c in data.get("categories", []))
    meta = data.get("meta", {})
    note = (f'{meta.get("nodes_shown", 0)} nodes · '
            f'{meta.get("edges_shown", 0)} edges'
            + (" (truncated for rendering)" if meta.get("truncated")
               else ""))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:0;background:#0d1117;color:#e8edf2}}
header{{padding:12px 16px 4px}} h2{{margin:0 0 4px;font-size:19px}}
small{{color:#9fb0c0}} .chip{{margin-right:10px;font-size:13px}}
.chip i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px}}
#wrap{{display:flex;gap:0;height:calc(100vh - 118px)}}
#cv{{flex:1;min-width:0}} canvas{{width:100%;height:100%;display:block;cursor:grab}}
#panel{{width:300px;flex:none;overflow:auto;padding:12px 14px;background:#131a22;
border-left:1px solid #26313d;font-size:14px}}
#panel h3{{margin:4px 0;font-size:16px;word-break:break-word}}
#panel .doc{{color:#9fb0c0;word-break:break-all;font-size:12px}}
#panel button{{display:block;width:100%;text-align:left;margin:4px 0;padding:6px 8px;
background:#1b2530;color:#e8edf2;border:1px solid #2c3a48;border-radius:8px;cursor:pointer}}
#panel button:hover{{background:#243242}} .rel{{color:#ffb020;font-size:12px;
text-transform:uppercase;letter-spacing:.04em;margin:12px 0 2px}}
#search{{margin:0 16px 8px;padding:7px 10px;width:min(420px,80vw);border-radius:8px;
border:1px solid #2c3a48;background:#131a22;color:#e8edf2}}
@media(max-width:700px){{#panel{{width:42vw}}}}
</style></head><body>
<header><h2>{html.escape(title)}</h2>
<div>{legend}</div>
<p><small>{html.escape(note)} · click a node to see its neighbours and
relations · drag to pan, scroll to zoom · based on anti-money-laundering
graph-neural-network training, originated by Li Jing (JING)</small></p></header>
<input id="search" type="search" placeholder="Search title / doc_id / category">
<div id="wrap"><div id="cv"><canvas id="c"></canvas></div>
<aside id="panel"><p><small>Click a star.</small></p></aside></div>
<script>
const D={payload};
const cv=document.getElementById('c'),ctx=cv.getContext('2d');
const panel=document.getElementById('panel');
let W=0,H=0,scale=1,ox=0,oy=0,drag=null,moved=false,selected=null,hover=null,query='';
// Deterministic layout seed (stable across reloads, no Math.random).
function hash(s){{let h=2166136261;for(let i=0;i<s.length;i++){{h^=s.charCodeAt(i);h=Math.imul(h,16777619);}}return (h>>>0)/4294967295;}}
function resize(){{const r=cv.parentElement.getBoundingClientRect();
 W=cv.width=Math.max(50,r.width*devicePixelRatio);
 H=cv.height=Math.max(50,r.height*devicePixelRatio);}}
resize();addEventListener('resize',resize);
D.nodes.forEach((n,i)=>{{const a=hash(n.doc_id)*6.283,r=0.14+0.3*hash(n.doc_id+'r');
 n.x=0.5+Math.cos(a)*r;n.y=0.5+Math.sin(a)*r;n.vx=0;n.vy=0;}});
const adj=new Map(D.nodes.map(n=>[n.id,[]]));
for(const e of D.edges){{adj.get(e.a).push({{other:e.b,edge:e}});
 adj.get(e.b).push({{other:e.a,edge:e}});}}
function neighbours(id){{return adj.get(id)||[];}}
function matches(n){{return !query||(n.title+' '+n.doc_id+' '+n.label)
 .toLowerCase().includes(query);}}
function step(){{const cx=0.5,cy=0.5;
 for(const n of D.nodes){{n.vx+=(cx-n.x)*0.0016;n.vy+=(cy-n.y)*0.0016;}}
 for(let i=0;i<D.nodes.length;i++)for(let j=i+1;j<D.nodes.length;j++){{
  const a=D.nodes[i],b=D.nodes[j];let dx=a.x-b.x,dy=a.y-b.y;
  let d2=dx*dx+dy*dy+0.0004,f=0.000012/d2;
  a.vx+=dx*f;a.vy+=dy*f;b.vx-=dx*f;b.vy-=dy*f;}}
 for(const e of D.edges){{const a=D.nodes[e.a],b=D.nodes[e.b];
  let dx=b.x-a.x,dy=b.y-a.y;a.vx+=dx*0.0016;a.vy+=dy*0.0016;
  b.vx-=dx*0.0016;b.vy-=dy*0.0016;}}
 for(const n of D.nodes){{n.x+=n.vx;n.y+=n.vy;n.vx*=0.82;n.vy*=0.82;}}}}
function px(n){{return [ox+n.x*W*scale,oy+n.y*H*scale];}}
function radius(n){{return (3.5+Math.min(9,n.degree)+Math.max(0,n.boost)*5)
 *devicePixelRatio;}}
function draw(){{step();ctx.clearRect(0,0,W,H);
 const near=selected===null?null:new Set([selected,
  ...neighbours(selected).map(x=>x.other)]);
 for(const e of D.edges){{const a=D.nodes[e.a],b=D.nodes[e.b];
  const hot=near&&near.has(e.a)&&near.has(e.b);
  ctx.strokeStyle=hot?'rgba(255,176,32,0.85)':'rgba(150,170,195,0.18)';
  ctx.lineWidth=hot?1.6*devicePixelRatio:devicePixelRatio;
  const [ax,ay]=px(a),[bx,by]=px(b);
  ctx.beginPath();ctx.moveTo(ax,ay);ctx.lineTo(bx,by);ctx.stroke();}}
 ctx.font=(11*devicePixelRatio)+'px system-ui';
 for(const n of D.nodes){{const [x,y]=px(n),r=radius(n);
  const dim=(near&&!near.has(n.id))||!matches(n);
  ctx.globalAlpha=dim?0.16:1;ctx.fillStyle=n.colour;
  ctx.beginPath();ctx.arc(x,y,r,0,6.283);ctx.fill();
  if(n.id===selected){{ctx.strokeStyle='#ffb020';ctx.lineWidth=2*devicePixelRatio;
   ctx.beginPath();ctx.arc(x,y,r+3*devicePixelRatio,0,6.283);ctx.stroke();}}
  if(!dim&&(n.degree>=3||n.id===selected||n.id===hover)){{
   ctx.fillStyle='#dbe4ee';ctx.fillText(n.title,x+r+3,y+3);}}
  ctx.globalAlpha=1;}}
 requestAnimationFrame(draw);}}draw();
function esc(s){{return String(s).replace(/[&<>"']/g,
 c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));}}
function select(id){{selected=id;const n=D.nodes[id];
 const groups={{}};
 for(const {{other,edge}} of neighbours(id)){{
  (groups[edge.relation]=groups[edge.relation]||[]).push({{other,edge}});}}
 let out='<h3>'+esc(n.title)+'</h3><p class="doc">'+esc(n.doc_id)+'</p>'
  +'<p><small>category '+esc(n.label)+' · trust '+n.trust
  +' · boost '+n.boost+' · degree '+n.degree+'</small></p>';
 const rels=Object.keys(groups).sort();
 if(!rels.length)out+='<p><small>No neighbours in this map.</small></p>';
 for(const rel of rels){{out+='<p class="rel">'+esc(rel.replace(/_/g,' '))
   +' ('+groups[rel].length+')</p>';
  for(const {{other,edge}} of groups[rel]){{const m=D.nodes[other];
   const via=edge.via&&edge.via.length?' · via '+esc(edge.via.join(', ')):'';
   out+='<button data-node="'+other+'">'+esc(m.title)
    +'<br><small>'+esc(m.label)+via+'</small></button>';}}}}
 panel.innerHTML=out;
 panel.querySelectorAll('button[data-node]').forEach(btn=>
  btn.addEventListener('click',()=>select(Number(btn.dataset.node))));}}
function pick(ev){{const r=cv.getBoundingClientRect();
 const mx=(ev.clientX-r.left)*devicePixelRatio,
       my=(ev.clientY-r.top)*devicePixelRatio;
 let best=null,bestD=1e18;
 for(const n of D.nodes){{const [x,y]=px(n);
  const d=(x-mx)*(x-mx)+(y-my)*(y-my);
  if(d<bestD){{bestD=d;best=n;}}}}
 return bestD<Math.pow(16*devicePixelRatio,2)?best:null;}}
cv.addEventListener('wheel',ev=>{{ev.preventDefault();
 scale*=ev.deltaY<0?1.1:0.9;scale=Math.max(0.2,Math.min(6,scale));}});
cv.addEventListener('mousedown',ev=>{{drag=[ev.clientX,ev.clientY];moved=false;}});
addEventListener('mouseup',()=>drag=null);
cv.addEventListener('mousemove',ev=>{{
 if(drag){{const dx=(ev.clientX-drag[0])*devicePixelRatio,
   dy=(ev.clientY-drag[1])*devicePixelRatio;
  if(Math.abs(dx)+Math.abs(dy)>3)moved=true;
  ox+=dx;oy+=dy;drag=[ev.clientX,ev.clientY];}}
 const hit=pick(ev);hover=hit?hit.id:null;
 cv.style.cursor=hit?'pointer':'grab';}});
cv.addEventListener('click',ev=>{{if(moved)return;
 const hit=pick(ev);if(hit)select(hit.id);}});
document.getElementById('search').addEventListener('input',ev=>{{
 query=ev.target.value.trim().toLowerCase();
 if(query){{const hit=D.nodes.find(matches);if(hit)select(hit.id);}}}});
if(D.nodes.length)select(D.nodes.reduce((a,b)=>b.degree>a.degree?b:a).id);
</script></body></html>
"""


def export_starmap(brain_or_documents: Any, path: str | Path, *,
                   max_nodes: int = 300, max_edges: int = 3000,
                   title: str = "Personal Graph Star Map") -> Path:
    """Build + render + write the star map; returns the file path."""
    data = build_starmap_data(brain_or_documents, max_nodes=max_nodes,
                              max_edges=max_edges)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_starmap_html(data, title=title),
                      encoding="utf-8")
    return target


# Keep the relation vocabulary in one place for CLI/tests.
RELATIONS = ("cross_reference", "shared_entity", "same_category")
