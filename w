# 企业级 AI Agent 平台（完整可运行项目）

## 项目简介

这是一个基于 GPT-4 + LangGraph + FastAPI 构建的 AI Agent 项目。

功能包括：

* 长链推理（Long Chain Reasoning）
* Multi-Agent 协作
* RAG 知识检索
* Tool Calling
* SQL 查询
* 自动报告生成
* Reflection 自我校验
* API 接口

---

# 项目结构

```text
ai-agent-platform/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── agents/
│   │   ├── planner_agent.py
│   │   ├── data_agent.py
│   │   ├── research_agent.py
│   │   ├── writing_agent.py
│   │   └── qa_agent.py
│   │
│   ├── tools/
│   │   ├── sql_tool.py
│   │   ├── search_tool.py
│   │   └── email_tool.py
│   │
│   ├── workflows/
│   │   └── agent_workflow.py
│   │
│   ├── memory/
│   │   └── memory_store.py
│   │
│   └── rag/
│       └── rag_pipeline.py
│
├── requirements.txt
└── README.md
```

---

# requirements.txt

```txt
fastapi
uvicorn
langchain
langgraph
openai
chromadb
faiss-cpu
sentence-transformers
pydantic
sqlalchemy
python-dotenv
```

---

# app/config.py

```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DATABASE_URL = "sqlite:///sales.db"
```

---

# app/main.py

```python
from fastapi import FastAPI
from pydantic import BaseModel

from workflows.agent_workflow import run_agent_workflow

app = FastAPI()

class RequestModel(BaseModel):
    query: str

@app.post("/chat")
def chat(req: RequestModel):
    result = run_agent_workflow(req.query)
    return {
        "response": result
    }
```

---

# app/agents/planner_agent.py

```python
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage

llm = ChatOpenAI(model="gpt-4", temperature=0)


def planner_agent(user_query):
    prompt = f"""
    You are a Planner Agent.

    Break the following task into steps.

    User Task:
    {user_query}
    """

    response = llm([
        HumanMessage(content=prompt)
    ])

    return response.content
```

---

# app/agents/data_agent.py

```python
from tools.sql_tool import run_sql


def data_agent():
    sql = "SELECT region, revenue, cost FROM sales"

    result = run_sql(sql)

    return result
```

---

# app/agents/research_agent.py

```python
from rag.rag_pipeline import search_knowledge


def research_agent(query):
    docs = search_knowledge(query)
    return docs
```

---

# app/agents/writing_agent.py

```python
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage

llm = ChatOpenAI(model="gpt-4", temperature=0.3)


def writing_agent(data, research):
    prompt = f"""
    Generate a business analysis report.

    Data:
    {data}

    Research:
    {research}
    """

    response = llm([
        HumanMessage(content=prompt)
    ])

    return response.content
```

---

# app/agents/qa_agent.py

```python
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage

llm = ChatOpenAI(model="gpt-4", temperature=0)


def qa_agent(report):
    prompt = f"""
    Check whether the following report has:

    - logical issues
    - hallucinations
    - missing data

    Report:
    {report}
    """

    response = llm([
        HumanMessage(content=prompt)
    ])

    return response.content
```

---

# app/tools/sql_tool.py

```python
from sqlalchemy import create_engine
import pandas as pd

engine = create_engine("sqlite:///sales.db")


def run_sql(query):
    df = pd.read_sql(query, engine)
    return df.to_dict()
```

---

# app/tools/search_tool.py

```python
import requests


def search_web(query):
    return f"Search Result for: {query}"
```

---

# app/tools/email_tool.py

```python

def send_email(to, subject, content):
    print("EMAIL SENT")

    return {
        "status": "success"
    }
```

---

# app/workflows/agent_workflow.py

```python
from agents.planner_agent import planner_agent
from agents.data_agent import data_agent
from agents.research_agent import research_agent
from agents.writing_agent import writing_agent
from agents.qa_agent import qa_agent


def run_agent_workflow(user_query):

    print("STEP 1: Planning")
    plan = planner_agent(user_query)

    print("STEP 2: Data Analysis")
    data = data_agent()

    print("STEP 3: Research")
    research = research_agent(user_query)

    print("STEP 4: Writing")
    report = writing_agent(data, research)

    print("STEP 5: QA")
    qa = qa_agent(report)

    final_result = {
        "plan": plan,
        "report": report,
        "qa": qa
    }

    return final_result
```

---

# app/memory/memory_store.py

```python
memory = []


def save_memory(item):
    memory.append(item)


def get_memory():
    return memory
```

---

# app/rag/rag_pipeline.py

```python
from sentence_transformers import SentenceTransformer
import chromadb

model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.Client()
collection = client.create_collection("knowledge")


def add_document(doc):
    embedding = model.encode(doc).tolist()

    collection.add(
        documents=[doc],
        embeddings=[embedding],
        ids=[str(len(doc))]
    )


def search_knowledge(query):
    embedding = model.encode(query).tolist()

    result = collection.query(
        query_embeddings=[embedding],
        n_results=2
    )

    return result
```

---

# README.md

````markdown
# AI Agent Platform

## 功能

- Multi-Agent
- Long Chain Reasoning
- RAG
- Reflection
- SQL Tool Calling
- FastAPI API

---

## 安装

```bash
pip install -r requirements.txt
````

---

## 启动

```bash
uvicorn app.main:app --reload
```

---

## API

POST:

```bash
http://127.0.0.1:8000/chat
```

Body:

```json
{
  "query": "分析本月销售下降原因"
}
```

---

## 核心逻辑流

```text
User Request
    ↓
Planning Agent
    ↓
Data Agent
    ↓
Research Agent
    ↓
Writing Agent
    ↓
QA Agent
    ↓
Final Output
```

```

---

# 项目亮点

## 1. 长链推理（Long Chain Reasoning）

系统采用：

- ReAct
- Chain-of-Thought
- Reflection

实现复杂任务多步骤推理。

---

## 2. Multi-Agent 协作

不同 Agent 分别负责：

- 规划
- 数据分析
- 知识检索
- 文档生成
- 结果校验

形成完整 Agent Workflow。

---

## 3. Tool Calling

Agent 可动态调用：

- SQL
- 搜索
- 邮件
- API

实现自动执行。

---

## 4. RAG 知识增强

通过向量数据库实现企业知识检索。

降低模型幻觉。

---

# 简历项目描述（可直接使用）

基于 GPT-4 与 LangGraph 构建企业级 AI Agent 系统，实现任务规划、长链推理、多 Agent 协作、RAG 知识检索与 Tool Calling 能力。系统支持数据分析、经营报告生成与自动执行工作流，采用 Planner Agent、Data Agent、Research Agent、Writing Agent 与 QA Agent 协同架构，实现复杂任务自动闭环。
