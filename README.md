# SignalThread

**Follow the signal. Understand the story.**

SignalThread is an AI-powered technology news intelligence platform designed to help AI professionals and technology students stay informed without manually browsing multiple news sources.

Instead of treating every article as an isolated piece of news, SignalThread aims to connect related coverage, identify meaningful developments, and make technology news searchable through an interactive research agent.

> **Project status:** Actively under development. Core article enrichment and the Gemini-assisted story relationship classifier have been implemented. Automated story grouping, personalized briefings, and the research agent are in progress.

## The Problem

Technology news is scattered across publications, company blogs, research platforms, and developer communities.

Keeping up with developments creates several problems:

- The same event is often reported by multiple sources.
- Important developments get buried under repetitive coverage.
- Finding news relevant to individual interests requires manual filtering.
- Understanding how a story has evolved requires searching through older articles.
- Traditional news aggregators provide articles but limited contextual understanding.

SignalThread aims to solve these problems by organizing news around developments and relationships rather than simply presenting a chronological list of articles.

## Core Features

### 1. Personalized Daily Briefing

Collects technology news from multiple sources and selects relevant developments based on user interests.

Planned capabilities:

- Multi-source news ingestion.
- Topic and entity extraction.
- Duplicate detection and story grouping.
- Relevance and importance-based ranking.
- AI-generated article summaries.
- Personalized daily news digests.

### 2. Story Intelligence

SignalThread aims to distinguish between articles reporting the same event and articles introducing genuinely new developments.

For example, multiple publications reporting a company's model announcement should be grouped as related coverage, while a later model update should be recognized as a new development.

The intended relationship categories are:

- `duplicate` — Repeated coverage of the same information.
- `related` — Articles discussing the same broader story or topic.
- `new_development` — An article introducing a distinct development in an existing story.
- `unrelated` — Articles that do not meaningfully belong together.

The story relationship classifier uses Gemini to examine candidate article pairs. Deterministic Python logic is intended to use these classifications to construct story groups.

### 3. Interactive News Research Agent

A conversational agent designed to answer questions about currently available and previously collected technology news.

Planned capabilities:

- Semantic retrieval over stored articles.
- Search for recent news when existing information is insufficient.
- Gemini function calling to select appropriate tools.
- Grounded answers based on retrieved articles.
- Source citations linking answers to original publications.

The initial agent will use two tools:

- `retrieve_articles(query)` — Retrieves relevant stored articles using semantic search.
- `search_recent_news(query)` — Searches recent articles using query terms, topics, and freshness.

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | React + Vite |
| Backend | Python + FastAPI |
| Database | PostgreSQL |
| Vector search | pgvector |
| ORM | SQLModel |
| Embeddings | Nomic Embed Text v1.5 |
| LLM | Google Gemini API |
| Agent orchestration | Gemini function calling |
| News ingestion | RSS, Hacker News API, arXiv API |
| Scheduling | APScheduler |
| Deployment | Docker |

### Embedding Strategy

SignalThread uses `nomic-embed-text-v1.5` for semantic representation of articles and search queries.

- Article embeddings use the `search_document:` task prefix.
- Search query embeddings use the `search_query:` task prefix.
- Embeddings have 768 dimensions.
- pgvector stores the embeddings alongside article-related data in PostgreSQL.

The embedding model runs locally, independently of the Gemini API. This keeps embedding generation separate from LLM-based enrichment.

## System Architecture

SignalThread has two primary workflows.

### A. Automated News Intelligence Pipeline

1. **Ingestion:** Fetch articles from RSS feeds, Hacker News, and arXiv.
2. **Normalization:** Standardize article metadata and content.
3. **Deduplication:** Detect repeated URLs and duplicate content.
4. **Story relationship analysis:** Identify candidate article relationships using semantic similarity and Gemini classification.
5. **AI enrichment:** Generate summaries and extract topics, entities, and importance scores.
6. **Embedding generation:** Generate article embeddings using Nomic.
7. **Storage:** Store articles, story relationships, metadata, and embeddings in PostgreSQL with pgvector.
8. **Personalized selection:** Filter and rank articles based on user interests, importance, and freshness.
9. **Briefing generation:** Generate a structured daily digest.

APScheduler is intended to trigger ingestion periodically.

### B. Interactive Research Agent

1. A user submits a question through the web application.
2. Gemini interprets the request and selects an appropriate tool.
3. Python executes the selected tool.
4. Relevant articles are retrieved from PostgreSQL or recent news is searched.
5. Retrieved evidence and source metadata are returned to Gemini.
6. Gemini generates a grounded response.
7. The frontend displays the answer with source citations.

The agent uses Python orchestration and Gemini function calling rather than a separate agent framework.

## Database Design

The planned database contains the following core tables:

| Table | Purpose |
|---|---|
| `articles` | Original article content, URLs, sources, dates, and metadata |
| `stories` | Groups of related articles |
| `article_stories` | Article-to-story relationships and relationship types |
| `article_chunks` | Text chunks and their vector embeddings |
| `user_preferences` | Audience profiles, topics, and interests |
| `conversations` | Research agent conversation records |
| `messages` | Individual user and agent messages |

## Current Development Status

| Component | Status |
|---|---|
| Gemini API integration | Implemented |
| Structured article enrichment | Implemented |
| Topic, entity, and importance extraction | Implemented |
| Gemini-assisted relationship classifier | V3 prompt frozen |
| Relationship classifier evaluation | Evaluated on 41 manually labelled article pairs |
| Automated story grouping | In progress |
| Topic-filtered article selection | Pending |
| Personalized daily briefings | Pending |
| Research retrieval tools | Pending |
| Gemini function-calling agent | Pending |
| Grounded source citations | Pending |
| React frontend | Pending |
| Docker-based deployment | Pending |

## Project Goals

The MVP focuses on demonstrating practical AI engineering concepts:

- Multi-source API integration and data ingestion.
- Semantic similarity and embedding-based retrieval.
- Story relationship classification and event organization.
- LLM-based structured extraction and summarization.
- Personalized ranking and information retrieval.
- Agentic tool calling and conversational research.
- Relational database design and vector search.
- Evaluation of retrieval and LLM-generated outputs.

## Running the Project

The local development setup and Docker configuration are being finalized.

Setup instructions will be added here once the backend, database, and frontend integration are ready for reproducible execution.

## Future Improvements

- More advanced story development tracking.
- Behavioral personalization based on user interactions.
- Trend discovery across related stories.
- Improved retrieval and ranking evaluation.
- Contradiction detection across sources.
- Expanded news source coverage.

---

SignalThread is an actively developed project exploring how LLMs, semantic retrieval, and agentic workflows can make technology news more useful and understandable.
