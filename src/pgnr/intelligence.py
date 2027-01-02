"""Smarter personal understanding: extraction, open loops, graph export.

Rule-based and inspectable by design.  An agent may layer an LLM extractor on
top, but the baseline must work offline, explain itself, and never invent a
preference the person did not state.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

from .corpus import Document

# (kind, patterns) — Chinese and English explicit statements.
_PATTERNS: list[tuple[str, list[str]]] = [
    ("constraint", [r"(?:不要|别|禁止|不能|不许)\s*(.{2,60})",
                    r"(?:never|do not|don't|must not)\s+(.{2,60})"]),
    ("preference", [r"(?:我喜欢|我偏好|我更喜欢|prefer)\s*(.{2,60})",
                    r"(?:我不喜欢|讨厌|dislike|hate)\s*(.{2,60})"]),
    ("style", [r"(?:以后|今后|from now on)[，,]?\s*(.{2,60})",
               r"(?:记住|remember)[：:]?\s*(.{2,80})"]),
    ("goal", [r"(?:我的目标是|目标是|我要|我想实现|my goal is|i want to)\s*(.{2,80})"]),
]


def extract_explicit(text: str) -> list[dict]:
    """Extract explicit preferences/constraints/goals from a person's message.

    Conservative: only first-person directive patterns, cleaned and capped.
    Returns candidates for ``PersonalBrain.remember`` with source
    ``extracted`` so provenance stays honest.
    """
    found: list[dict] = []
    seen: set[str] = set()
    for kind, patterns in _PATTERNS:
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.I):
                snippet = match.group(0).strip(" 。.!！?？,，;；")
                if len(snippet) < 4 or snippet.lower() in seen:
                    continue
                seen.add(snippet.lower())
                found.append({"kind": kind, "text": snippet[:120],
                              "confidence": 0.75, "source": "extracted"})
    return found[:8]


_OPEN_LOOP = re.compile(
    r"(TODO|FIXME|待办|下一步|跟进|未完成|pending|follow[- ]?up|next step)",
    re.I)
_DECISION = re.compile(
    r"(决定|拍板|定下来|已确认|decided|decision:|agreed to)", re.I)


def extract_open_loops(documents: list[Document], *, limit: int = 20) -> list[dict]:
    """Unfinished business mentioned in the corpus, with citations."""
    loops = []
    for doc in documents:
        for line in doc.text.splitlines():
            line = line.strip(" -*#")
            if len(line) >= 8 and _OPEN_LOOP.search(line):
                loops.append({"text": line[:180], "doc_id": doc.doc_id})
                if len(loops) >= limit:
                    return loops
    return loops


def extract_decisions(documents: list[Document], *, limit: int = 20) -> list[dict]:
    """Recorded decisions, so the agent does not re-litigate settled calls."""
    decisions = []
    for doc in documents:
        for line in doc.text.splitlines():
            line = line.strip(" -*#")
            if len(line) >= 8 and _DECISION.search(line):
                decisions.append({"text": line[:180], "doc_id": doc.doc_id})
                if len(decisions) >= limit:
                    return decisions
    return decisions


def export_graph_html(brain, path: str | Path, *, max_nodes: int = 220) -> Path:
    """Self-contained interactive graph view (no external assets).

    Documents coloured by category, sized by personal affinity; edges are
    explicit cross-references.  Opens in any browser, works offline.
    """
    docs = brain.documents[:max_nodes]
    index = {d.doc_id: i for i, d in enumerate(docs)}
    categories = sorted({d.label for d in docs})
    palette = ["#4f8cff", "#ffb020", "#37c978", "#ff6b6b", "#9b7bff",
               "#22b8cf", "#f06595", "#a3b18a", "#e0a458", "#6c757d"]
    colour = {c: palette[i % len(palette)] for i, c in enumerate(categories)}
    nodes = [{"id": i, "label": d.title[:42], "doc": d.doc_id,
              "cat": d.label, "colour": colour[d.label],
              "boost": round(float(brain.state["doc_affinity"].get(d.doc_id, 0.0)), 3)}
             for i, d in enumerate(docs)]
    edges = []
    for a, b in brain.retriever.fact_pairs:
        da, db = brain.documents[a].doc_id, brain.documents[b].doc_id
        if da in index and db in index:
            edges.append({"a": index[da], "b": index[db]})
    data = json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False).replace("</", "<\\/")
    legend = "".join(
        f'<span style="color:{colour[c]}">●</span> {html.escape(c)}&nbsp;&nbsp;'
        for c in categories)
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Personal Graph Neural Brain</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#101418;color:#e8edf2}}
canvas{{background:#161c22;border-radius:12px;width:100%;height:78vh}}
small{{color:#9fb0c0}}</style></head><body>
<h2>Personal Graph Neural Brain</h2>
<p>{legend}</p><p><small>Drag to pan, scroll to zoom, hover a node for its doc_id.
Node size grows with learned affinity. Based on anti-money-laundering
graph-neural-network training, originated by Li Jing (JING).</small></p>
<canvas id="c"></canvas><p id="tip"></p>
<script>
const D={data};const cv=document.getElementById('c'),ctx=cv.getContext('2d');
let W,H,scale=1,ox=0,oy=0,drag=null;
function resize(){{W=cv.width=cv.clientWidth*devicePixelRatio;H=cv.height=cv.clientHeight*devicePixelRatio;}}
resize();addEventListener('resize',resize);
D.nodes.forEach((n,i)=>{{const a=i/D.nodes.length*6.283,r=Math.min(W,H)*0.36;
 n.x=W/2+Math.cos(a)*r*(0.55+0.45*Math.random());n.y=H/2+Math.sin(a)*r*(0.55+0.45*Math.random());n.vx=0;n.vy=0;}});
function step(){{for(const n of D.nodes){{n.vx+=(W/2-n.x)*0.0004;n.vy+=(H/2-n.y)*0.0004;}}
 for(let i=0;i<D.nodes.length;i++)for(let j=i+1;j<D.nodes.length;j++){{const a=D.nodes[i],b=D.nodes[j];
  let dx=a.x-b.x,dy=a.y-b.y,d2=dx*dx+dy*dy+40,f=2600/d2;a.vx+=dx*f*0.01;a.vy+=dy*f*0.01;b.vx-=dx*f*0.01;b.vy-=dy*f*0.01;}}
 for(const e of D.edges){{const a=D.nodes[e.a],b=D.nodes[e.b];let dx=b.x-a.x,dy=b.y-a.y;
  a.vx+=dx*0.002;a.vy+=dy*0.002;b.vx-=dx*0.002;b.vy-=dy*0.002;}}
 for(const n of D.nodes){{n.x+=n.vx;n.y+=n.vy;n.vx*=0.86;n.vy*=0.86;}}}}
function draw(){{step();ctx.clearRect(0,0,W,H);ctx.save();ctx.translate(ox,oy);ctx.scale(scale,scale);
 ctx.strokeStyle='rgba(160,180,200,0.25)';ctx.lineWidth=1;
 for(const e of D.edges){{const a=D.nodes[e.a],b=D.nodes[e.b];ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();}}
 ctx.font=`${{11*devicePixelRatio}}px system-ui`;
 for(const n of D.nodes){{const r=(5+Math.max(0,n.boost)*7)*devicePixelRatio;
  ctx.fillStyle=n.colour;ctx.beginPath();ctx.arc(n.x,n.y,r,0,6.283);ctx.fill();
  ctx.fillStyle='#dbe4ee';ctx.fillText(n.label,n.x+r+3,n.y+3);}}
 ctx.restore();requestAnimationFrame(draw);}}draw();
cv.onwheel=e=>{{e.preventDefault();scale*=e.deltaY<0?1.1:0.9;}};
cv.onmousedown=e=>drag=[e.clientX,e.clientY];
cv.onmouseup=()=>drag=null;
cv.onmousemove=e=>{{if(drag){{ox+=(e.clientX-drag[0])*devicePixelRatio;oy+=(e.clientY-drag[1])*devicePixelRatio;drag=[e.clientX,e.clientY];}}
 const r=cv.getBoundingClientRect(),mx=((e.clientX-r.left)*devicePixelRatio-ox)/scale,
 my=((e.clientY-r.top)*devicePixelRatio-oy)/scale;
 const hit=D.nodes.find(n=>(n.x-mx)**2+(n.y-my)**2<180);
 document.getElementById('tip').textContent=hit?hit.doc+'  ['+hit.cat+'] boost='+hit.boost:'';}};
</script></body></html>"""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(page, encoding="utf-8")
    return target
