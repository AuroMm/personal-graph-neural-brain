# Framework adapters (LangChain / CrewAI / AutoGen / OpenAI Agents)

All adapters wrap the same brain. Start it once:

```bash
pgnr onboard --yes
PGNR_SOURCES=~/notes:~/skills PGNR_STATE=~/.pgnr pgnr serve --port 8765
```

## Generic HTTP tool (works everywhere)

```python
import requests
BRAIN = "http://127.0.0.1:8765"
context = requests.post(f"{BRAIN}/context", json={"task": task}).json()["context"]
requests.post(f"{BRAIN}/feedback", json={"query": task, "used": used_doc_ids})
```

## LangChain

```python
from langchain_core.tools import tool
import requests

@tool
def brain_context(task: str) -> str:
    """Cited context about the person before acting."""
    return requests.post("http://127.0.0.1:8765/context",
                         json={"task": task}).json()["context"]
```

## CrewAI

```python
from crewai.tools import tool
import requests

@tool("brain_context")
def brain_context(task: str) -> str:
    """Cited context about the person before acting."""
    return requests.post("http://127.0.0.1:8765/context",
                         json={"task": task}).json()["context"]
```

## OpenAI Agents SDK / AutoGen

Register the same HTTP calls as function tools; the JSON schemas mirror the
MCP tools in `src/pgnr/mcp_server.py` (`brain_context`, `brain_query`,
`brain_remember`, `brain_note`, `brain_feedback`, `brain_profile`,
`brain_forget`).

## Direct Python (no server)

```python
from pgnr import PersonalBrain
brain = PersonalBrain(["~/notes", "~/skills"], "~/.pgnr")
brief = brain.context_pack(task)
```
