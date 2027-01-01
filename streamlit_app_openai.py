"""Government / Constitution Intelligence Assistant — standalone OpenAI interface.

Run with:
    C:/Users/rkvai/anaconda3/envs/uma_env/python.exe -m streamlit run streamlit_app_openai.py
"""

import asyncio
import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime
from math import sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from dotenv import load_dotenv


st.set_page_config(
    page_title="Government intelligence assistant",
    page_icon=":material/account_balance:",
    layout="wide",
)


APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env")
load_dotenv()

# This is the standalone OpenAI edition. No other model or embedding service is used.
openai_index_name = "regulations_faiss_openai_index"
openai_index_candidates = [
    Path.cwd() / openai_index_name,
    APP_DIR / openai_index_name,
    Path.home() / "Downloads" / "Capstone_UMA" / openai_index_name,
]
DEFAULT_INDEX_PATH = Path(
    os.getenv(
        "OPENAI_FAISS_INDEX_PATH",
        str(next((path for path in openai_index_candidates if path.exists()), openai_index_candidates[0])),
    )
)
DEFAULT_MEMORY_PATH = Path(
    os.getenv(
        "OPENAI_MEMORY_PATH",
        str(Path.cwd() / "government_intelligence_long_term_memory_openai.json"),
    )
)
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.2-sol")
LLM_LABEL = LLM_MODEL
EMBEDDING_LABEL = "OpenAI text-embedding-3-small"
SIMILARITY_THRESHOLD = 0.85

AGENT_KEYS = {
    "objective": "Objective Definer",
    "regulatory": "Regulatory Intelligence",
    "formulation": "Formulation Agent",
}

BASE_BEHAVIOR_PROMPTS = {
    "objective": """Adaptive behavior layer for the Objective Definer.
Keep the role focused on objective understanding, scope, requirements, constraints, dependencies, assumptions, and clarification. Do not conduct regulatory research or formulate the final operational plan.""",
    "regulatory": """Adaptive behavior layer for Regulatory Intelligence.
Keep the role focused on retrieved evidence, traceable applicability assessment, and evidence gaps. Do not invent legal authority or produce the final operational plan.""",
    "formulation": """Adaptive behavior layer for the Formulation Agent.
Keep the role focused on operational planning, alternatives, verification gates, dependencies, approvals, and uncertainty. Do not conduct new regulatory research or invent legal authority.""",
}


def initialise_ui_state():
    """Initialize per-browser-session UI state in one place."""
    st.session_state.setdefault("conversation", [])
    st.session_state.setdefault("latest_run", None)
    st.session_state.setdefault("run_history", [])
    st.session_state.setdefault("last_user_request", "")
    st.session_state.setdefault("plan_state", {"status": "No plan yet", "reason": ""})
    st.session_state.setdefault("last_adaptation", None)
    st.session_state.setdefault("comparison_result", None)


def cosine_similarity(left, right):
    if not left or not right or len(left) != len(right):
        return 0.0
    denominator = sqrt(sum(value * value for value in left)) * sqrt(
        sum(value * value for value in right)
    )
    return sum(a * b for a, b in zip(left, right)) / denominator if denominator else 0.0


def create_embeddings():
    """Return OpenAI embeddings for FAISS retrieval and long-term memory."""
    from langchain_openai import OpenAIEmbeddings

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required. Add it to this app folder's .env file.")
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=api_key,
        chunk_size=100,
        max_retries=2,
        timeout=30,
    )


def create_llm():
    """Use OpenAI's Responses route so regulatory function tools keep reasoning enabled."""
    from crewai.llms.providers.openai.completion import OpenAICompletion

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required. Add it to this app folder's .env file.")
    return OpenAICompletion(
        model=LLM_MODEL,
        api_key=api_key,
        api="responses",
        timeout=30,
        max_completion_tokens=1200,
        # Low keeps routine objective and RAG work responsive while remaining
        # compatible with the model. The Responses API also supports tool use.
        reasoning_effort="low",
    )


class GovernmentMemoryManager:
    """Controller-only owner of append-only long-term JSON memory."""

    def __init__(self, path, embedding_adapter, threshold=SIMILARITY_THRESHOLD):
        self.path = Path(path)
        self.embedding_adapter = embedding_adapter
        self.threshold = threshold

    def load(self):
        if not self.path.exists():
            return {"objectives": []}
        with self.path.open("r", encoding="utf-8") as file:
            memory = json.load(file)
        if not isinstance(memory, dict) or not isinstance(memory.get("objectives"), list):
            raise ValueError("Long-term memory must contain an 'objectives' list.")
        return memory

    def _save_atomically(self, memory):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            "w", encoding="utf-8", delete=False, dir=self.path.parent, suffix=".json"
        ) as temporary_file:
            json.dump(memory, temporary_file, ensure_ascii=False, indent=2)
            temporary_path = Path(temporary_file.name)
        temporary_path.replace(self.path)
        

    def find_candidate_matches(self, objective):
        query_vector = self.embedding_adapter.embed_query(objective)
        matches = []
        for record in self.load()["objectives"]:
            stored_vector = record.get("objective_embedding")
            if not stored_vector:
                continue
            similarity = cosine_similarity(query_vector, stored_vector)
            if similarity >= self.threshold:
                matches.append({"record": record, "similarity": similarity})
        return sorted(matches, key=lambda item: item["similarity"], reverse=True)

    def historical_context(self, objective, max_assessments=2):
        matches = self.find_candidate_matches(objective)
        if not matches:
            return "No prior sufficiently similar objective was found in long-term memory."

        blocks = []
        for match in matches[:2]:
            record = match["record"]
            assessments = record.get("regulatory_assessments", [])[-max_assessments:]
            summaries = []
            for assessment in assessments:
                summary = assessment.get(
                    "regulatory_gaps_summary",
                    assessment.get("full_assessment_text", "No retained summary."),
                )
                summaries.append(f"Assessment {assessment.get('assessment_date')}: {summary}")
            blocks.append(
                f"Candidate objective {record.get('objective_id')} "
                f"(similarity {match['similarity']:.2f}): {record.get('objective', '')}\n"
                + "\n".join(summaries)
            )
        return "\n\n".join(blocks)

    def append_assessment(self, objective, assessment):
        """Append an assessment; never replace a prior investigation."""
        memory = self.load()
        matches = self.find_candidate_matches(objective)
        if matches:
            record_id = matches[0]["record"]["objective_id"]
            record = next(item for item in memory["objectives"] if item["objective_id"] == record_id)
            record.setdefault("regulatory_assessments", []).append(assessment)
            outcome = f"Appended a new assessment to {record_id} (similarity {matches[0]['similarity']:.2f})."
        else:
            ids = [
                int(str(item.get("objective_id", "OBJ0"))[3:])
                for item in memory["objectives"]
                if str(item.get("objective_id", "")).startswith("OBJ")
                and str(item.get("objective_id"))[3:].isdigit()
            ]
            objective_id = f"OBJ{(max(ids) if ids else 0) + 1:03d}"
            record = {
                "objective_id": objective_id,
                "objective": objective,
                "date_created": assessment["assessment_date"],
                "objective_embedding": self.embedding_adapter.embed_documents([objective])[0],
                "regulatory_assessments": [assessment],
            }
            memory["objectives"].append(record)
            outcome = f"Created {objective_id} and stored its first assessment."
        self._save_atomically(memory)
        return outcome


class PromptAdaptationManager:
    """Standalone, append-only feedback store and behavior-prompt version manager."""

    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        if not self.path.exists():
            return {"feedback": [], "agents": {}}
        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("Prompt-adaptation memory must be a JSON object.")
        data.setdefault("feedback", [])
        data.setdefault("agents", {})
        return data

    def _save_atomically(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            "w", encoding="utf-8", delete=False, dir=self.path.parent, suffix=".json"
        ) as temporary_file:
            json.dump(data, temporary_file, ensure_ascii=False, indent=2)
            temporary_path = Path(temporary_file.name)
        temporary_path.replace(self.path)

    def _versions(self, data, agent_key):
        if agent_key not in AGENT_KEYS:
            raise ValueError("Unknown agent selected for behavior adaptation.")
        agent = data["agents"].setdefault(
            agent_key,
            {
                "active_version": 0,
                "versions": [
                    {
                        "version": 0,
                        "date": "baseline",
                        "feedback": "Original behavior prompt.",
                        "instruction": "No user behavior adjustments have been applied.",
                    }
                ],
            },
        )
        return agent

    def _behavior_prompt_from_data(self, data, agent_key, version=None):
        agent = self._versions(data, agent_key)
        selected_version = agent["active_version"] if version is None else version
        version_records = [
            item for item in agent["versions"] if item["version"] <= selected_version
        ]
        if not version_records or version_records[-1]["version"] != selected_version:
            raise ValueError("Requested behavior-prompt version was not found.")
        applied_adjustments = version_records[1:]
        adjustment_text = (
            "No user behavior adjustments have been applied."
            if not applied_adjustments
            else "\n".join(
                f"{index}. Feedback: {item['feedback']}\n   Applied instruction: {item['instruction']}"
                for index, item in enumerate(applied_adjustments, start=1)
            )
        )
        return (
            f"{BASE_BEHAVIOR_PROMPTS[agent_key]}\n\n"
            "Non-negotiable rule: the adaptive instruction is subordinate to the agent's "
            "existing role boundaries, evidence rules, memory restrictions, and safety rules.\n\n"
            f"Behavior version: {selected_version}\n"
            f"Applied behavior adjustments:\n{adjustment_text}"
        )

    def behavior_prompt(self, agent_key, version=None):
        return self._behavior_prompt_from_data(self.load(), agent_key, version)

    def active_version(self, agent_key):
        data = self.load()
        return self._versions(data, agent_key)["active_version"]

    def apply_feedback(self, agent_key, feedback):
        """Store a user-approved behavior adjustment without a model call."""
        feedback = feedback.strip()
        if not feedback:
            raise ValueError("Describe the expected behavior before applying an adaptation.")
        data = self.load()
        agent = self._versions(data, agent_key)
        before_version = agent["active_version"]
        before_prompt = self._behavior_prompt_from_data(data, agent_key, before_version)
        after_version = before_version + 1
        instruction = (
            "Follow this user-requested style or behavior adjustment when it does not "
            f"conflict with the non-negotiable rules: {feedback}"
        )
        agent["versions"].append(
            {
                "version": after_version,
                "date": date.today().isoformat(),
                "feedback": feedback,
                "instruction": instruction,
            }
        )
        agent["active_version"] = after_version
        feedback_id = f"FDB{len(data['feedback']) + 1:03d}"
        record = {
            "feedback_id": feedback_id,
            "date": date.today().isoformat(),
            "agent": agent_key,
            "user_feedback": feedback,
            "before_prompt_version": before_version,
            "after_prompt_version": after_version,
            "applied_instruction": instruction,
            "reason": "Explicit user-requested behavior adjustment.",
        }
        data["feedback"].append(record)
        after_prompt = self._behavior_prompt_from_data(data, agent_key, after_version)
        self._save_atomically(data)
        return {**record, "before_prompt": before_prompt, "after_prompt": after_prompt}

    def history(self):
        return list(reversed(self.load()["feedback"]))


class EngineeringLogManager:
    """Append-only engineering observations for Phase 9 evaluation and failure analysis."""

    def __init__(self, path):
        self.path = Path(path)

    def append(self, event):
        records = []
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as file:
                records = json.load(file)
        if not isinstance(records, list):
            raise ValueError("Engineering log must be a JSON list.")
        records.append(event)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=self.path.parent, suffix=".json") as temp:
            json.dump(records, temp, ensure_ascii=False, indent=2)
            temporary_path = Path(temp.name)
        temporary_path.replace(self.path)


def classify_failure(error):
    text = str(error).lower()
    if isinstance(error, asyncio.TimeoutError):
        return "timeout"
    if "getaddrinfo" in text or "name resolution" in text:
        return "network_dns"
    if "429" in text or "resource_exhausted" in text or "rate_limit" in text or "insufficient_quota" in text:
        return "quota_or_rate_limit"
    return "agent_or_tool_error"


@dataclass
class Runtime:
    embeddings: object
    vectorstore: object
    retriever: object
    memory_manager: GovernmentMemoryManager


@st.cache_resource(show_spinner=False)
def load_memory_runtime(memory_path_text):
    """Load only the configured embeddings and JSON memory for non-RAG follow-ups."""
    load_dotenv()
    embeddings = create_embeddings()
    return Runtime(
        embeddings=embeddings,
        vectorstore=None,
        retriever=None,
        memory_manager=GovernmentMemoryManager(memory_path_text, embeddings),
    )


@st.cache_resource(show_spinner=False)
def load_runtime(index_path_text, memory_path_text, retrieval_k):
    """Load costly shared resources once per app server and configuration."""
    from langchain_community.vectorstores import FAISS

    load_dotenv()
    index_path = Path(index_path_text)
    if not index_path.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. Set the correct path in the sidebar."
        )
    embeddings = create_embeddings()
    vectorstore = FAISS.load_local(
        str(index_path), embeddings, allow_dangerous_deserialization=True
    )
    return Runtime(
        embeddings=embeddings,
        vectorstore=vectorstore,
        retriever=vectorstore.as_retriever(search_kwargs={"k": retrieval_k}),
        memory_manager=GovernmentMemoryManager(memory_path_text, embeddings),
    )


def format_retrieved_document(document, rank, max_characters):
    source = Path(str(document.metadata.get("source", "unknown source"))).name
    page = document.metadata.get("page")
    page_display = int(page) + 1 if isinstance(page, int) else "not available"
    section = (
        document.metadata.get("section")
        or document.metadata.get("title")
        or "not identified in metadata"
    )
    passage = (document.page_content or "").strip()
    if len(passage) > max_characters:
        passage = passage[:max_characters].rstrip() + " … [display truncated]"
    return (
        f"[Retrieved passage {rank}]\n"
        f"Source PDF: {source}\n"
        f"PDF page (1-based): {page_display}\n"
        f"Section/title metadata: {section}\n"
        f"Passage:\n{passage}"
    )


def create_regulation_tools(runtime, retrieval_trace, max_passage_characters):
    from crewai.tools import tool

    @tool("Search Federal Regulations")
    def search_federal_regulations(query: str) -> str:
        """Search the local FAISS federal-regulation index for evidence passages.

        Use focused natural-language queries about the structured objective, activity,
        funding, controls, approvals, or legal/administrative question. The tool returns
        source PDF and page metadata but never decides legal applicability itself.
        """
        if not query or not query.strip():
            return "No search performed: query was empty."
        documents = runtime.retriever.invoke(query.strip())
        if not documents:
            return "NO RELEVANT PASSAGES RETRIEVED from the indexed document collection."

        trace_sources = []
        rendered = []
        for rank, document in enumerate(documents, start=1):
            rendered.append(
                format_retrieved_document(document, rank, max_passage_characters)
            )
            trace_sources.append(
                {
                    "source": Path(
                        str(document.metadata.get("source", "unknown source"))
                    ).name,
                    "page": document.metadata.get("page"),
                }
            )
        retrieval_trace.append(
            {"query": query.strip(), "retrieved_count": len(documents), "sources": trace_sources}
        )
        return "\n\n".join(rendered)

    @tool("List Indexed Regulation Documents")
    def list_indexed_regulation_documents(topic: str) -> str:
        """List PDF filenames represented in the local FAISS index.

        The topic is context only. The result reports corpus coverage, not legal applicability.
        """
        sources = set()
        for docstore_id in runtime.vectorstore.index_to_docstore_id.values():
            document = runtime.vectorstore.docstore.search(docstore_id)
            if hasattr(document, "metadata") and document.metadata.get("source"):
                sources.add(Path(str(document.metadata["source"])).name)
        if not sources:
            return "The index did not expose source PDF metadata. Corpus coverage cannot be confirmed."
        return "Indexed PDF sources:\n" + "\n".join(f"- {source}" for source in sorted(sources))

    return [search_federal_regulations, list_indexed_regulation_documents]


def formulation_planning_kwargs(llm, effort="medium"):
    """Return planning configuration for the Formulation Agent only."""
    try:
        from crewai import PlanningConfig
    except ImportError:
        try:
            from crewai.agent.planning_config import PlanningConfig
        except ImportError:
            PlanningConfig = None

    if PlanningConfig is not None:
        try:
            config = PlanningConfig(
                reasoning_effort=effort, max_steps=6, max_attempts=2, llm=llm
            )
        except TypeError:
            try:
                config = PlanningConfig(llm=llm)
            except TypeError:
                config = PlanningConfig()
        return {"planning_config": config}
    return {"reasoning": True, "max_reasoning_attempts": 2}


def build_crew(runtime, limits, adaptation_manager):
    """Create a fresh, quiet Crew for one request; the UI owns execution visibility."""
    from crewai import Agent, Crew, Process, Task

    load_dotenv()
    llm = create_llm()
    retrieval_trace = []
    objective_behavior = adaptation_manager.behavior_prompt("objective")
    regulatory_behavior = adaptation_manager.behavior_prompt("regulatory")
    formulation_behavior = adaptation_manager.behavior_prompt("formulation")
    regulation_tools = create_regulation_tools(
        runtime, retrieval_trace, limits["passage_characters"]
    )

    objective_agent = Agent(
        role="Objective Definer",
        goal="Turn the user's government request into a precise structured objective without conducting legal research or proposing the final operational plan.",
        backstory="You are a neutral government problem analyst. You distinguish facts, interpretations, constraints, dependencies, and missing information. You may use controller-provided session and historical context, but never access the RAG store or persistent files yourself.\n\n" + objective_behavior,
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=limits["objective_iterations"],
    )
    regulatory_agent = Agent(
        role="Regulatory Intelligence",
        goal="Investigate retrieved regulatory evidence, classify applicability carefully, and identify evidence gaps without creating the final operational plan.",
        backstory="You are a careful regulatory evidence analyst. You use the provided retrieval tools and controller-provided historical assessment context. You never access persistent files. You never invent regulations, provisions, statutory authority, permissions, or legal conclusions.\n\n" + regulatory_behavior,
        llm=llm,
        tools=regulation_tools,
        verbose=False,
        allow_delegation=False,
        max_iter=limits["regulatory_iterations"],
    )
    formulation_agent = Agent(
        role="Formulation Agent",
        goal="Synthesize the structured objective and regulatory assessment into a multi-step, uncertainty-aware operational action plan for human review.",
        backstory="You are a government operations formulation analyst. You have no direct access to persistent memory or retrieval tools. You treat confirmed applicability as evidence-backed, possible applicability as conditional, insufficient evidence as unresolved, and not applicable as excluded only for the assessed action. You never invent legal authority.\n\n" + formulation_behavior,
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=limits["formulation_iterations"],
        **formulation_planning_kwargs(llm, "high"),
    )

    objective_task = Task(
        description="""
Structure the following government request:

{government_request}

Recent conversation context for interpreting this request:
{session_context}

Controller-provided historical objective context:
{objective_history_context}

Use the recent conversation only to resolve follow-up references and continuity. Do not treat earlier assumptions, recommendations, or unverified statements as established facts.

Produce these headings exactly:
1. Primary objective
2. Sub-objectives
3. Requirements
4. Constraints
5. Dependencies
6. Relevant context and known facts
7. Assumptions and interpretations (clearly labelled)
8. Missing information / clarification questions

Do not conduct regulatory research, access the RAG collection, make legal determinations, or formulate the final operational plan.
        """,
        agent=objective_agent,
        expected_output="A structured objective with primary objective, sub-objectives, requirements, constraints, dependencies, context, assumptions, and unknowns.",
    )
    regulatory_task = Task(
        description="""
Investigate the regulatory evidence relevant to this government request:

{government_request}

Use the Objective Definer's task output as the authoritative objective specification.

Shared recent conversation context:
{session_context}

Controller-provided historical regulatory-assessment context (may be empty):
{regulatory_history_context}

Required method:
1. Use 'List Indexed Regulation Documents' to understand corpus coverage.
2. Form focused retrieval queries from the structured objective and relevant activities, funding, controls, or approvals.
3. Use 'Search Federal Regulations' as needed. Base corpus claims only on retrieved passages.
4. Use exactly one of these statuses for every table row: Confirmed applicability; Possible applicability; Insufficient evidence; Not applicable.

Your final answer must contain exactly two components:

### Regulatory assessment table
One Markdown table, and no second regulatory table, with precisely these columns:
| Regulation | Relevant provision | What it establishes | Applicability status | Supporting evidence |

Cite source filename and returned PDF page in Supporting evidence. Do not name a provision unless it is visible in retrieved material.

### Regulatory gaps summary
Write 4–5 concise labelled lines covering: objective aspects without support in the collection; missing authority/provisions; conditions requiring verification; evidence limitations; and material uncertainty.

Safeguards: absence from the collection is not proof that a regulation does not exist. Do not write the final action plan, invent law, treat plausibility as confirmation, or claim authoritative legal validity.
        """,
        agent=regulatory_agent,
        context=[objective_task],
        expected_output="Exactly one evidence-backed regulatory assessment table and one 4–5-line regulatory gaps summary using the four agreed applicability statuses.",
    )
    formulation_task = Task(
        description="""
Formulate an operational action plan using the Objective Definer and Regulatory Intelligence outputs. Do not access memory, retrieve new evidence, or conduct legal research.

Shared recent conversation context:
{session_context}

Produce:
1. Restated objective and desired outcome.
2. Established regulatory requirements/constraints, tied to Confirmed applicability evidence.
3. Conditional requirements and verification gates for Possible applicability and Insufficient evidence.
4. Two or three operational alternatives when useful, including feasible alternatives if one path is pending verification.
5. A recommended multi-step plan. For each step include the action, dependencies, responsible function (do not invent an agency), evidence/verification needed, and completion evidence.
6. Clearly separated operational recommendations, human approvals, legal/financial/administrative verification, risks, and process/outcome metrics.

Rules: Regulatory gaps are not automatic blockers. Continue planning feasible work while placing unresolved execution-dependent authority or approval before the affected action. Never invent legal authority, funding, eligibility, deadlines, or approvals. This is decision support for human review, not execution.
        """,
        agent=formulation_agent,
        context=[objective_task, regulatory_task],
        expected_output="A sequenced, uncertainty-aware operational plan that distinguishes evidence-backed requirements from recommendations and verification needs.",
    )
    return (
        Crew(
            agents=[objective_agent, regulatory_agent, formulation_agent],
            tasks=[objective_task, regulatory_task, formulation_task],
            process=Process.sequential,
            planning=False,
            verbose=False,
        ),
        retrieval_trace,
    )


def format_session_context(conversation, max_messages=5):
    """Return the five most recent shared conversation messages for any selected agent."""
    recent_messages = conversation[-max_messages:]
    if not recent_messages:
        return "No earlier messages are available in this session."
    return "\n".join(
        f"{message['role'].title()}: {message['content']}" for message in recent_messages
    )


def split_regulatory_output(raw_output):
    marker = "### Regulatory gaps summary"
    if marker in raw_output:
        table, gaps = raw_output.split(marker, 1)
        return table.strip(), gaps.strip()
    return raw_output.strip(), "See the full assessment text; the expected gaps heading was not detected."


async def run_government_intelligence(request, conversation, runtime, limits, adaptation_manager):
    """Controller entry point; only it reads/writes long-term memory."""
    if not request or not request.strip():
        raise ValueError("The request cannot be empty.")

    session_context = format_session_context(conversation)
    historical_context = runtime.memory_manager.historical_context(request.strip())
    crew, retrieval_trace = build_crew(runtime, limits, adaptation_manager)
    result = await crew.kickoff_async(
        inputs={
            "government_request": request.strip(),
            "session_context": session_context,
            "objective_history_context": historical_context,
            "regulatory_history_context": historical_context,
        }
    )

    regulatory_raw = result.tasks_output[1].raw
    assessment_table, gaps_summary = split_regulatory_output(regulatory_raw)
    assessment = {
        "assessment_date": date.today().isoformat(),
        "regulatory_assessment_table": assessment_table,
        "regulatory_gaps_summary": gaps_summary,
        "full_assessment_text": regulatory_raw,
        "retrieval_sources": retrieval_trace,
    }
    memory_update = runtime.memory_manager.append_assessment(request.strip(), assessment)
    formulation_raw = result.tasks_output[2].raw
    conversation.append({"role": "assistant", "content": formulation_raw})
    return {
        "request": request.strip(),
        "objective": result.tasks_output[0].raw,
        "regulatory": regulatory_raw,
        "formulation": formulation_raw,
        "retrieval_trace": retrieval_trace,
        "memory_update": memory_update,
        "historical_context": historical_context,
        "session_context": session_context,
    }


def build_guarded_stages(runtime, limits, adaptation_manager):
    """Build three small CrewAI stages so the controller can enforce stage safeguards."""
    from crewai import Agent, Crew, Process, Task

    load_dotenv()
    llm = create_llm()
    trace = []
    tools = create_regulation_tools(runtime, trace, limits["passage_characters"])
    objective_agent = Agent(
        role="Objective Definer", goal="Create a structured objective without legal research or final planning.",
        backstory="You are a neutral government problem analyst.\n\n" + adaptation_manager.behavior_prompt("objective"),
        llm=llm, verbose=False, allow_delegation=False, max_iter=limits["objective_iterations"],
    )
    regulatory_agent = Agent(
        role="Regulatory Intelligence", goal="Assess retrieved regulatory evidence and gaps without final planning.",
        backstory="You are a careful regulatory evidence analyst.\n\n" + adaptation_manager.behavior_prompt("regulatory"),
        llm=llm, tools=tools, verbose=False, allow_delegation=False, max_iter=limits["regulatory_iterations"],
    )
    formulation_agent = Agent(
        role="Formulation Agent", goal="Create an uncertainty-aware operational plan from supplied objective and evidence.",
        backstory="You are a government operations formulation analyst.\n\n" + adaptation_manager.behavior_prompt("formulation"),
        llm=llm, verbose=False, allow_delegation=False, max_iter=limits["formulation_iterations"],
        **formulation_planning_kwargs(llm, "high"),
    )
    objective_task = Task(
        description="""Structure {government_request} using shared context {session_context} and historical objective context {objective_history_context}. Return: Primary objective; Sub-objectives; Requirements; Constraints; Dependencies; Relevant context and known facts; Assumptions and interpretations; Missing information / clarification questions. Do not research regulations or create the final plan.""",
        agent=objective_agent, expected_output="Structured objective.",
    )
    regulatory_task = Task(
        description="""Investigate regulatory evidence for {government_request}. Structured objective: {objective_output}. Shared context: {session_context}. Historical assessment context: {regulatory_history_context}. Use the RAG tools. Return exactly two components: (1) one Markdown table with Regulation | Relevant provision | What it establishes | Applicability status | Supporting evidence, using only Confirmed applicability, Possible applicability, Insufficient evidence, or Not applicable; (2) a 4–5-line Regulatory gaps summary. Never invent authority or create the final plan.""",
        agent=regulatory_agent, expected_output="Regulatory table and gaps summary.",
    )
    formulation_task = Task(
        description="""Create an operational plan for {government_request}. Structured objective: {objective_output}. Regulatory assessment: {regulatory_output}. Shared context: {session_context}. Separate evidence-backed requirements, operational recommendations, and verification needs. Include alternatives, dependencies, approvals, risks, metrics, and verification gates. Do not invent authority or retrieve new evidence.""",
        agent=formulation_agent, expected_output="Evidence-aware operational plan.",
    )
    return {
        "objective": Crew(agents=[objective_agent], tasks=[objective_task], process=Process.sequential, planning=False, verbose=False),
        "regulatory": Crew(agents=[regulatory_agent], tasks=[regulatory_task], process=Process.sequential, planning=False, verbose=False),
        "formulation": Crew(agents=[formulation_agent], tasks=[formulation_task], process=Process.sequential, planning=False, verbose=False),
    }, trace


async def guarded_stage(stage_name, crew, inputs, timeout_seconds):
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(crew.kickoff_async(inputs=inputs), timeout=timeout_seconds)
        return {
            "stage": stage_name, "status": "completed", "duration_seconds": round(time.perf_counter() - started, 2),
            "output": result.tasks_output[0].raw,
        }
    except Exception as error:
        return {
            "stage": stage_name, "status": "failed", "duration_seconds": round(time.perf_counter() - started, 2),
            "failure_class": classify_failure(error), "error": str(error),
        }


async def run_guarded_full_workflow(request, conversation, runtime, limits, adaptation_manager, log_manager):
    """Preserve Objective → Regulatory → Formulation flow with bounded, observable stages."""
    run_id = f"RUN{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
    context = format_session_context(conversation)
    historical_context = runtime.memory_manager.historical_context(request)
    stages, retrieval_trace = build_guarded_stages(runtime, limits, adaptation_manager)
    records = []
    objective = await guarded_stage("Objective Definer", stages["objective"], {
        "government_request": request, "session_context": context, "objective_history_context": historical_context,
    }, limits["objective_timeout_seconds"])
    records.append({key: value for key, value in objective.items() if key != "output"})
    if objective["status"] != "completed":
        event = {"run_id": run_id, "timestamp": datetime.now().isoformat(), "workflow": "full_plan", "status": "failed", "stages": records}
        log_manager.append(event)
        return {"completed": False, "stages": records, "failure": objective, "engineering_event": event}

    regulatory = await guarded_stage("Regulatory Intelligence", stages["regulatory"], {
        "government_request": request, "objective_output": objective["output"], "session_context": context,
        "regulatory_history_context": historical_context,
    }, limits["regulatory_timeout_seconds"])
    records.append({key: value for key, value in regulatory.items() if key != "output"})
    if regulatory["status"] != "completed":
        event = {"run_id": run_id, "timestamp": datetime.now().isoformat(), "workflow": "full_plan", "status": "failed", "stages": records}
        log_manager.append(event)
        return {"completed": False, "stages": records, "failure": regulatory, "engineering_event": event}

    table, gaps = split_regulatory_output(regulatory["output"])
    assessment = {"assessment_date": date.today().isoformat(), "regulatory_assessment_table": table, "regulatory_gaps_summary": gaps, "full_assessment_text": regulatory["output"], "retrieval_sources": retrieval_trace}
    memory_update = runtime.memory_manager.append_assessment(request, assessment)
    formulation = await guarded_stage("Formulation Agent", stages["formulation"], {
        "government_request": request, "objective_output": objective["output"], "regulatory_output": regulatory["output"], "session_context": context,
    }, limits["formulation_timeout_seconds"])
    records.append({key: value for key, value in formulation.items() if key != "output"})
    event = {"run_id": run_id, "timestamp": datetime.now().isoformat(), "workflow": "full_plan", "status": "completed" if formulation["status"] == "completed" else "failed", "stages": records, "retrieval_calls": len(retrieval_trace)}
    log_manager.append(event)
    if formulation["status"] != "completed":
        return {"completed": False, "stages": records, "failure": formulation, "engineering_event": event, "memory_update": memory_update}
    conversation.append({"role": "assistant", "content": formulation["output"]})
    return {"completed": True, "request": request, "objective": objective["output"], "regulatory": regulatory["output"], "formulation": formulation["output"], "retrieval_trace": retrieval_trace, "memory_update": memory_update, "historical_context": historical_context, "session_context": context, "stages": records, "engineering_event": event}


def route_follow_up(message, has_plan):
    """Choose a specialist without an extra LLM call or a full-Crew execution."""
    text = message.lower()
    regulatory_terms = (
        "rag", "regulation", "regulatory", "evidence", "source", "citation",
        "retrieve", "retrieval", "law", "provision", "statute", "pdf", "section",
    )
    objective_terms = (
        "objective", "goal", "scope", "constraint", "requirement", "dependency",
        "clarify the problem", "what are we trying", "affected",
    )
    plan_terms = (
        "plan", "step", "recommendation", "implementation", "alternative", "risk",
        "dependency", "approval", "verification gate", "metric",
    )
    scores = {
        "regulatory": sum(term in text for term in regulatory_terms),
        "objective": sum(term in text for term in objective_terms),
        "formulation": sum(term in text for term in plan_terms),
    }
    best_route = max(scores, key=scores.get)
    if scores[best_route] == 0:
        return "formulation" if has_plan else "objective"
    return best_route


def indicates_material_change(message, output, marker):
    """Use the specialist's required marker with a cautious user-message fallback."""
    if marker in output.upper():
        return True
    change_terms = ("change", "instead", "add", "remove", "expand", "new requirement", "must now")
    return any(term in message.lower() for term in change_terms)


def latest_artifact(run, key, fallback="No earlier artifact is available."):
    if not run:
        return fallback
    value = run.get(key, fallback)
    return value[:7000] + "\n[Earlier output truncated for this clarification.]" if len(value) > 7000 else value


async def run_follow_up(
    message, conversation, route, runtime, full_runtime, limits, latest_run, adaptation_manager
):
    """Run one appropriate specialist for a clarification, never the whole Crew."""
    from crewai import Agent, Crew, Process, Task

    load_dotenv()
    llm = create_llm()
    session_context = format_session_context(conversation)
    objective_artifact = latest_artifact(latest_run, "objective")
    regulatory_artifact = latest_artifact(latest_run, "regulatory")
    formulation_artifact = latest_artifact(latest_run, "formulation")
    memory_update = None
    retrieval_trace = []
    behavior_prompt = adaptation_manager.behavior_prompt(route)

    if route == "objective":
        history = runtime.memory_manager.historical_context(message)
        agent = Agent(
            role="Objective Definer",
            goal="Clarify or refine the current objective without researching regulations or creating an operational plan.",
            backstory="You explain objectives, scope, requirements, constraints, dependencies, and missing information. You receive shared recent conversation context and controller-provided history only.\n\n" + behavior_prompt,
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=limits["objective_iterations"],
        )
        description = """
Answer the user's objective-related follow-up.

User message:
{message}

Shared recent conversation context:
{session_context}

Latest structured objective:
{objective_artifact}

Relevant long-term objective history:
{historical_context}

Explain the answer clearly. Start with exactly one line:
CHANGE ASSESSMENT: MATERIAL CHANGE
or
CHANGE ASSESSMENT: CLARIFICATION ONLY

Use MATERIAL CHANGE only if the objective, scope, requirements, constraints, dependencies, or intended outcome has substantively changed. Do not perform regulatory research or create a plan.
        """
        task_inputs = {
            "message": message,
            "session_context": session_context,
            "objective_artifact": objective_artifact,
            "historical_context": history,
        }
        label = "Objective Definer"
    elif route == "regulatory":
        if full_runtime is None:
            raise RuntimeError("The local FAISS index must be available for a regulatory follow-up.")
        regulation_tools = create_regulation_tools(
            full_runtime, retrieval_trace, limits["passage_characters"]
        )
        history = full_runtime.memory_manager.historical_context(message)
        agent = Agent(
            role="Regulatory Intelligence",
            goal="Answer evidence and RAG follow-ups using retrieved passages without producing a final operational plan.",
            backstory="You are a careful regulatory evidence analyst. You may use RAG tools, but never invent legal authority or treat absent local evidence as proof of absence.\n\n" + behavior_prompt,
            llm=llm,
            tools=regulation_tools,
            verbose=False,
            allow_delegation=False,
            max_iter=limits["regulatory_iterations"],
        )
        description = """
Answer the user's regulatory-evidence follow-up.

User message:
{message}

Shared recent conversation context:
{session_context}

Latest structured objective:
{objective_artifact}

Latest regulatory assessment:
{regulatory_artifact}

Relevant long-term assessment history:
{historical_context}

Use the regulatory tools whenever evidence needs checking. Cite returned sources/pages when relying on a passage. Start with exactly one line:
EVIDENCE IMPACT: MATERIAL NEW EVIDENCE
or
EVIDENCE IMPACT: CLARIFICATION ONLY

Use MATERIAL NEW EVIDENCE only when retrieved evidence changes a regulatory constraint, applicability classification, or verification requirement. Do not create the final operational plan.
        """
        task_inputs = {
            "message": message,
            "session_context": session_context,
            "objective_artifact": objective_artifact,
            "regulatory_artifact": regulatory_artifact,
            "historical_context": history,
        }
        label = "Regulatory Intelligence"
    else:
        agent = Agent(
            role="Formulation Agent",
            goal="Clarify the current operational plan without conducting new retrieval or generating a replacement full plan.",
            backstory="You explain plan steps, alternatives, dependencies, approvals, risks, and verification gates. You have no direct retrieval access.\n\n" + behavior_prompt,
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=limits["formulation_iterations"],
            **formulation_planning_kwargs(llm, "high"),
        )
        description = """
Answer the user's plan-related follow-up.

User message:
{message}

Shared recent conversation context:
{session_context}

Latest structured objective:
{objective_artifact}

Latest regulatory assessment:
{regulatory_artifact}

Latest operational plan:
{formulation_artifact}

Clarify the existing plan only. Do not retrieve new evidence, claim new legal authority, or silently replace the plan. If the user requests a new full plan, explain that they should use the Come up with a plan button.
        """
        task_inputs = {
            "message": message,
            "session_context": session_context,
            "objective_artifact": objective_artifact,
            "regulatory_artifact": regulatory_artifact,
            "formulation_artifact": formulation_artifact,
        }
        label = "Formulation Agent"

    task = Task(description=description, agent=agent, expected_output="A concise, source-safe clarification.")
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, planning=False, verbose=False)
    result = await crew.kickoff_async(inputs=task_inputs)
    output = result.tasks_output[0].raw

    if route == "regulatory":
        table, gaps = split_regulatory_output(output)
        assessment = {
            "assessment_date": date.today().isoformat(),
            "assessment_type": "regulatory_follow_up",
            "regulatory_assessment_table": table,
            "regulatory_gaps_summary": gaps,
            "full_assessment_text": output,
            "retrieval_sources": retrieval_trace,
        }
        objective_for_memory = latest_run.get("request", message) if latest_run else message
        memory_update = full_runtime.memory_manager.append_assessment(
            objective_for_memory, assessment
        )

    return {
        "route": route,
        "label": label,
        "output": output,
        "session_context": session_context,
        "retrieval_trace": retrieval_trace,
        "memory_update": memory_update,
    }


async def run_prompt_version_test(
    agent_key, test_prompt, behavior_version, adaptation_manager, full_runtime, limits
):
    """Run one optional test response for a selected saved behavior-prompt version.

    This function intentionally does not write to conversation, regulatory memory, or feedback memory.
    """
    from crewai import Agent, Crew, Process, Task

    load_dotenv()
    llm = create_llm()
    behavior_prompt = adaptation_manager.behavior_prompt(agent_key, behavior_version)

    if agent_key == "objective":
        agent = Agent(
            role="Objective Definer",
            goal="Answer the behavior-comparison test as an objective specialist.",
            backstory="You are a neutral government problem analyst.\n\n" + behavior_prompt,
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=limits["objective_iterations"],
        )
        description = """Respond to this behavior-comparison test as the Objective Definer:\n\n{test_prompt}\n\nDo not conduct regulatory research or formulate a final operational plan."""
    elif agent_key == "regulatory":
        if full_runtime is None:
            raise RuntimeError("The FAISS index is required to test Regulatory Intelligence.")
        trace = []
        tools = create_regulation_tools(full_runtime, trace, limits["passage_characters"])
        agent = Agent(
            role="Regulatory Intelligence",
            goal="Answer the behavior-comparison test using traceable local evidence.",
            backstory="You are a careful regulatory evidence analyst.\n\n" + behavior_prompt,
            llm=llm,
            tools=tools,
            verbose=False,
            allow_delegation=False,
            max_iter=limits["regulatory_iterations"],
        )
        description = """Respond to this behavior-comparison test as Regulatory Intelligence:\n\n{test_prompt}\n\nUse tools only when needed. Do not create a final operational plan."""
    else:
        agent = Agent(
            role="Formulation Agent",
            goal="Answer the behavior-comparison test as an operational-planning specialist.",
            backstory="You are a government operations formulation analyst.\n\n" + behavior_prompt,
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=limits["formulation_iterations"],
            **formulation_planning_kwargs(llm, "high"),
        )
        description = """Respond to this behavior-comparison test as the Formulation Agent:\n\n{test_prompt}\n\nDo not retrieve new evidence or invent legal authority."""

    task = Task(description=description, agent=agent, expected_output="A response for side-by-side behavior comparison.")
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, planning=False, verbose=False)
    result = await crew.kickoff_async(inputs={"test_prompt": test_prompt})
    return result.tasks_output[0].raw


def run_async(coroutine):
    """Run the Crew coroutine from Streamlit's synchronous script execution."""
    return asyncio.run(coroutine)


def render_workflow_overview(run):
    st.subheader("Workflow at a glance", anchor=False)
    cards = st.columns(3)
    agent_cards = [
        ("1", "Objective Definer", "Structured objective", ":material/target:"),
        ("2", "Regulatory Intelligence", "Evidence table + gaps", ":material/manage_search:"),
        ("3", "Formulation Agent", "Operational action plan", ":material/account_tree:"),
    ]
    for column, (number, title, output, icon) in zip(cards, agent_cards):
        with column.container(border=True):
            st.caption(f"Stage {number} {icon}")
            st.markdown(f"**{title}**")
            st.caption(output)
            st.badge("Completed" if run else "Waiting", icon=":material/check_circle:" if run else ":material/schedule:", color="green" if run else "gray")

    with st.container(border=True):
        st.markdown("**Controller and memory boundary**")
        st.caption(
            "The controller sends recent conversation context only to Agent 1, sends historical assessment context to Agents 1 and 2, and appends Agent 2's current evidence report to long-term JSON memory. Agent 3 has no direct memory access."
        )


def render_agent_work(run):
    st.subheader("Agent work", anchor=False)
    agents = [
        ("Objective Definer", ":material/target:", run["objective"]),
        ("Regulatory Intelligence", ":material/manage_search:", run["regulatory"]),
        ("Formulation Agent", ":material/account_tree:", run["formulation"]),
    ]
    for title, icon, output in agents:
        with st.expander(f"{icon} {title}", expanded=title == "Formulation Agent"):
            st.markdown(output)


def render_evidence_and_memory(run, memory_path):
    st.subheader("Evidence and memory", anchor=False)
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Retrieval trace**")
        if not run["retrieval_trace"]:
            st.caption("No retrieval calls were recorded for this request.")
        else:
            for call_number, trace in enumerate(run["retrieval_trace"], start=1):
                with st.expander(
                    f"Search {call_number}: {trace['retrieved_count']} chunks", expanded=call_number == 1
                ):
                    st.caption(f"Query: {trace['query']}")
                    st.json(trace["sources"])
    with right.container(border=True):
        st.markdown("**Long-term memory update**")
        st.success(run["memory_update"], icon=":material/save:")
        st.caption(f"JSON memory file: {memory_path}")
        with st.expander("Context supplied to the controller"):
            st.markdown("**Five-message session context shared with all three agents**")
            st.code(run["session_context"], language="text")
            st.markdown("**Historical context supplied to Agents 1 and 2**")
            st.code(run["historical_context"], language="text")


def render_engineering_review(run, log_path):
    st.subheader("Engineering review", anchor=False)
    with st.container(border=True):
        st.markdown("**Latest execution record**")
        st.caption(f"Append-only evaluation log: {log_path}")
        st.json(run.get("engineering_event", {}))
        st.markdown("**Interpretation**")
        st.write(
            "Each stage records completion state and elapsed time. A timeout, network/DNS issue, quota issue, or tool/agent error is classified instead of being shown as a completed plan."
        )


initialise_ui_state()

# The approved low-heat limits are fixed rather than selectable in the interface.
limits = {
    # The objective stage is a concise, non-RAG task: one model iteration keeps
    # the OpenAI path responsive and avoids duplicate analysis.
    "objective_iterations": 1,
    "regulatory_iterations": 3,
    "formulation_iterations": 2,
    "passage_characters": 1400,
    "retrieval_k": 3,
    "objective_timeout_seconds": 45,
    "regulatory_timeout_seconds": 90,
    "formulation_timeout_seconds": 90,
}


def choose_one(label, options, default, key):
    """Use the modern control when available, with a safe fallback for older Streamlit installs."""
    if hasattr(st, "segmented_control"):
        return st.segmented_control(label, options, default=default, key=key)
    return st.radio(label, options, index=options.index(default), key=key)


@st.dialog("Modify agent behavior")
def behavior_adaptation_dialog(adaptation_manager):
    st.caption(
        "This standalone module updates only the selected agent's adaptive behavior layer. "
        "It does not call the language model or run the Crew."
    )
    with st.form("behavior_adaptation_form"):
        selected_agent = st.selectbox(
            "Select an agent",
            list(AGENT_KEYS),
            format_func=lambda key: AGENT_KEYS[key],
            key="adaptation_agent_selector",
        )
        feedback = st.text_area(
            "Describe the expected behavior",
            placeholder="Example: Explain regulatory gaps in shorter, plain-language sentences.",
            key="adaptation_feedback_text",
            height=140,
        )
        submitted = st.form_submit_button(
            "Apply adaptation", type="primary", icon=":material/tune:"
        )
    if submitted:
        try:
            st.session_state.last_adaptation = adaptation_manager.apply_feedback(
                selected_agent, feedback
            )
            st.session_state.comparison_result = None
            st.rerun()
        except ValueError as error:
            st.error(str(error), icon=":material/error:")


def mark_plan_needs_refresh(reason):
    if st.session_state.latest_run:
        st.session_state.plan_state = {"status": "Needs refresh", "reason": reason}


with st.sidebar:
    st.title("Run settings")
    st.caption("Quiet mode is always on: Crew and agent verbosity are disabled.")
    index_path = st.text_input("FAISS index path", value=str(DEFAULT_INDEX_PATH), key="ui_index_path")
    memory_path = st.text_input("Long-term memory path", value=str(DEFAULT_MEMORY_PATH), key="ui_memory_path")
    st.caption("Follow-ups use at most five recent conversation messages.")
    st.caption("Only use an index that you created and trust.")
    if st.button("Clear this browser conversation", icon=":material/delete_sweep:"):
        st.session_state.conversation = []
        st.session_state.latest_run = None
        st.session_state.last_user_request = ""
        st.session_state.plan_state = {"status": "No plan yet", "reason": ""}
        st.toast("Browser-session conversation cleared.")
        st.rerun()

adaptation_path = Path(memory_path).with_name("agent_prompt_adaptations.json")
adaptation_manager = PromptAdaptationManager(adaptation_path)
engineering_log_path = Path(memory_path).with_name("engineering_evaluation_log.json")
engineering_log_manager = EngineeringLogManager(engineering_log_path)

st.title("Government intelligence assistant", anchor=False)
st.caption("Decision support for structured objectives, evidence-based regulatory assessment, and operational planning. It does not execute government actions or provide authoritative legal determinations.")

metric_a, metric_b, metric_c = st.columns(3)
metric_a.metric("LLM", LLM_LABEL)
metric_b.metric("Embeddings", EMBEDDING_LABEL)
metric_c.metric("Mode", "Quiet follow-ups")

render_workflow_overview(st.session_state.latest_run)

plan_state = st.session_state.plan_state
with st.container(border=True):
    st.markdown("**Plan status**")
    if plan_state["status"] == "Current":
        st.success("Current plan is aligned with the latest full Crew run.", icon=":material/check_circle:")
    elif plan_state["status"] == "Needs refresh":
        st.warning(f"Needs refresh: {plan_state['reason']}", icon=":material/refresh:")
    else:
        st.caption("No full plan has been created in this browser session.")
    with st.container(horizontal=True):
        plan_requested = st.button(
            "Come up with a plan",
            type="primary",
            icon=":material/account_tree:",
            help="Runs Objective Definer → Regulatory Intelligence → Formulation Agent once.",
        )
        modify_behavior_requested = st.button(
            "Modify agent behavior",
            icon=":material/tune:",
            help="Store feedback and update one agent's future behavior prompt without calling the language model.",
        )

if modify_behavior_requested:
    behavior_adaptation_dialog(adaptation_manager)

adaptation = st.session_state.last_adaptation
if adaptation:
    st.subheader("Adaptive behavior", anchor=False)
    with st.container(border=True):
        st.success(
            f"Applied {adaptation['feedback_id']} to {AGENT_KEYS[adaptation['agent']]}: behavior version {adaptation['after_prompt_version']} is now active.",
            icon=":material/check_circle:",
        )
        st.caption(
            "The comparison below is a prompt-version record. Viewing it does not call the language model."
        )
        before_column, after_column = st.columns(2)
        with before_column:
            st.markdown(f"**Before — version {adaptation['before_prompt_version']}**")
            st.code(adaptation["before_prompt"], language="text")
        with after_column:
            st.markdown(f"**After — version {adaptation['after_prompt_version']}**")
            st.code(adaptation["after_prompt"], language="text")
        st.markdown("**What changed and why**")
        st.write(
            f"The behavior layer now adds: {adaptation['applied_instruction']} "
            f"This was applied because: {adaptation['reason']}"
        )

        with st.expander("Optional side-by-side response test", icon=":material/compare_arrows:"):
            st.warning(
                "This optional test makes two language-model calls—one with the earlier prompt version and one with the current version. It does not run the Crew or write feedback/memory.",
                icon=":material/info:",
            )
            test_prompt = st.text_area(
                "Test question",
                placeholder="Enter one question to compare the earlier and adapted behavior.",
                key="adaptation_test_prompt",
                height=100,
            )
            run_comparison = st.button(
                "Run optional side-by-side test",
                icon=":material/play_arrow:",
                disabled=not bool(test_prompt.strip()),
            )
            if run_comparison:
                try:
                    with st.status("Running the optional comparison…", expanded=True) as status:
                        full_runtime = None
                        if adaptation["agent"] == "regulatory":
                            status.write("Loading the local FAISS index for the regulatory test.")
                            full_runtime = load_runtime(index_path, memory_path, limits["retrieval_k"])
                        status.write("Testing the earlier saved behavior prompt.")
                        before_response = run_async(
                            run_prompt_version_test(
                                adaptation["agent"],
                                test_prompt,
                                adaptation["before_prompt_version"],
                                adaptation_manager,
                                full_runtime,
                                limits,
                            )
                        )
                        status.write("Testing the current adapted behavior prompt.")
                        after_response = run_async(
                            run_prompt_version_test(
                                adaptation["agent"],
                                test_prompt,
                                adaptation["after_prompt_version"],
                                adaptation_manager,
                                full_runtime,
                                limits,
                            )
                        )
                        status.update(label="Optional comparison completed", state="complete", expanded=False)
                    st.session_state.comparison_result = {
                        "agent": adaptation["agent"],
                        "test_prompt": test_prompt,
                        "before_version": adaptation["before_prompt_version"],
                        "after_version": adaptation["after_prompt_version"],
                        "before_response": before_response,
                        "after_response": after_response,
                    }
                except Exception as error:
                    st.error(f"The optional comparison did not complete: {error}", icon=":material/error:")

        comparison = st.session_state.comparison_result
        if comparison and comparison["agent"] == adaptation["agent"]:
            st.markdown("**Optional behavior test results**")
            before_column, after_column = st.columns(2)
            with before_column:
                st.markdown(f"**Earlier behavior — version {comparison['before_version']}**")
                st.markdown(comparison["before_response"])
            with after_column:
                st.markdown(f"**Adapted behavior — version {comparison['after_version']}**")
                st.markdown(comparison["after_response"])

        with st.expander("Stored feedback history", icon=":material/history:"):
            st.json(adaptation_manager.history())

st.subheader("Conversation", anchor=False)
if not st.session_state.conversation:
    st.info("Ask about an objective, evidence, or an existing plan. The app will choose one specialist for ordinary follow-ups. Use the plan button only when you want the full three-agent workflow.", icon=":material/chat:")
    example_prompt = st.pills(
        "Example prompt",
        [
            "Help structure an objective for improving emergency food distribution.",
            "What evidence should I look for in the available regulations?",
        ],
        selection_mode="single",
        label_visibility="collapsed",
        key="example_prompt",
    )
else:
    example_prompt = None

for message in st.session_state.conversation:
    avatar = None if message["role"] == "user" else ":material/robot_2:"
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("route"):
            st.caption(f"Routed to: {message['route']}")
        st.markdown(message["content"])

typed_prompt = st.chat_input(
    "Describe an objective or ask a follow-up…",
    key="government_request_input",
    submit_mode="disable",
)
prompt = typed_prompt or example_prompt
run_slot = st.container()

if plan_requested and not st.session_state.last_user_request:
    st.warning(
        "Enter an objective or question in the conversation first. Then this button will engage all three agents.",
        icon=":material/chat:",
    )
elif plan_requested:
    try:
        with run_slot.status("Running the full three-agent workflow…", expanded=True, state="running") as status:
            status.write("Preparing five-message shared conversation context.")
            status.write("Loading the configured FAISS index if needed.")
            runtime = load_runtime(index_path, memory_path, limits["retrieval_k"])
            status.write("Stage 1/3: Objective Definer (45-second limit).")
            status.write("Stage 2/3: Regulatory Intelligence (90-second limit).")
            status.write("Stage 3/3: Formulation Agent (90-second limit).")
            run = run_async(
                run_guarded_full_workflow(
                    st.session_state.last_user_request,
                    st.session_state.conversation,
                    runtime,
                    limits,
                    adaptation_manager,
                    engineering_log_manager,
                )
            )
            for stage in run["stages"]:
                status.write(f"{stage['stage']}: {stage['status']} in {stage['duration_seconds']} seconds.")
            if run["completed"]:
                status.write("Appending the current regulatory assessment through the memory manager.")
                status.update(label="Full plan completed", state="complete", expanded=False)
            else:
                status.update(label="Full plan stopped safely", state="error", expanded=True)
        if run["completed"]:
            st.session_state.latest_run = run
            st.session_state.run_history.append(run)
            st.session_state.plan_state = {"status": "Current", "reason": ""}
            with st.chat_message("assistant", avatar=":material/account_tree:"):
                st.caption("Routed to: Full three-agent workflow")
                st.markdown(run["formulation"])
        else:
            failure = run["failure"]
            st.error(
                f"{failure['stage']} stopped safely after {failure['duration_seconds']} seconds. "
                f"Failure class: {failure.get('failure_class', 'unknown')}. No incomplete plan was presented.",
                icon=":material/error:",
            )
            if failure.get("error"):
                st.caption(f"Technical reason: {failure['error']}")
    except Exception as error:
        st.error(f"The full workflow did not complete: {error}", icon=":material/error:")

elif prompt:
    st.session_state.conversation.append({"role": "user", "content": prompt.strip()})
    st.session_state.last_user_request = prompt.strip()
    route = route_follow_up(prompt, has_plan=bool(st.session_state.latest_run))
    route_label = {
        "objective": "Objective Definer",
        "regulatory": "Regulatory Intelligence",
        "formulation": "Formulation Agent",
    }[route]
    with st.chat_message("user"):
        st.markdown(prompt)
    try:
        with run_slot.status(f"Routing to {route_label}…", expanded=True, state="running") as status:
            status.write("Preparing up to five recent conversation messages for the selected specialist.")
            memory_runtime = load_memory_runtime(memory_path)
            full_runtime = None
            if route == "regulatory":
                status.write("Loading the local FAISS index for the regulatory follow-up.")
                full_runtime = load_runtime(index_path, memory_path, limits["retrieval_k"])
            followup_timeout = {
                "objective": limits["objective_timeout_seconds"],
                "regulatory": limits["regulatory_timeout_seconds"],
                "formulation": limits["formulation_timeout_seconds"],
            }[route]
            follow_up = run_async(
                asyncio.wait_for(
                    run_follow_up(
                    prompt,
                    st.session_state.conversation,
                    route,
                    memory_runtime,
                    full_runtime,
                    limits,
                    st.session_state.latest_run,
                        adaptation_manager,
                    ),
                    timeout=followup_timeout,
                )
            )
            status.update(label=f"{follow_up['label']} responded", state="complete", expanded=False)

        if route == "objective" and indicates_material_change(
            prompt, follow_up["output"], "CHANGE ASSESSMENT: MATERIAL CHANGE"
        ):
            mark_plan_needs_refresh("The Objective Definer identified a material objective change.")
        if route == "regulatory" and indicates_material_change(
            prompt, follow_up["output"], "EVIDENCE IMPACT: MATERIAL NEW EVIDENCE"
        ):
            mark_plan_needs_refresh("Regulatory Intelligence found material new evidence or a changed verification requirement.")

        response = f"**Routed to: {follow_up['label']}**\n\n{follow_up['output']}"
        if follow_up["memory_update"]:
            response += f"\n\n:material/save: {follow_up['memory_update']}"
        st.session_state.conversation.append(
            {"role": "assistant", "content": response, "route": follow_up["label"]}
        )
        with st.chat_message("assistant", avatar=":material/robot_2:"):
            st.caption(f"Routed to: {follow_up['label']}")
            st.markdown(follow_up["output"])
            if follow_up["memory_update"]:
                st.caption(follow_up["memory_update"])
    except Exception as error:
        st.error(f"The follow-up did not complete: {error}", icon=":material/error:")

run = st.session_state.latest_run
if run:
    st.space("small")
    workspace = choose_one(
        "Inspect the latest full plan",
        ["Agent work", "Evidence and memory", "Engineering review"],
        "Agent work",
        "workspace_view",
    )
    if workspace == "Agent work":
        render_agent_work(run)
    elif workspace == "Evidence and memory":
        render_evidence_and_memory(run, memory_path)
    else:
        render_engineering_review(run, engineering_log_path)

