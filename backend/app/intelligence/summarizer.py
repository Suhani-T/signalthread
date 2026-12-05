
from pydantic import BaseModel, Field

from google.genai import types

import time 

from backend.app.intelligence.gemini_client import (
    get_gemini_client,
    get_gemini_model,
)

ENRICHMENT_PROMPT_VERSION = "2026-12-03-v1"

class ArticleEnrichment(BaseModel):
    """Validated AI-generated metadata for an article."""

    summary: str = Field(
        min_length=20,
        max_length=1200
    )

    topics: list[str] = Field(
        min_length=1,
        max_length=8
    )

    entities: list[str] = Field(
        max_length=15
    )

    importance_score: float = Field(
        ge=0.0,
        le=1.0
    )



def prepare_article_text(article):
    parts = [
        f"Title: {article.title}",
        f"Source: {article.source}",
    ]

    if article.published_at:
        parts.append(f"Published at: {article.published_at}")

    if article.description and article.description.strip():
        parts.append(f"Description: {article.description.strip()}")

    if article.content and article.content.strip():
        parts.append(f"Article content: {article.content.strip()}")

    has_content = bool(article.content and article.content.strip())
    has_description = bool(
        article.description and article.description.strip()
    )

    if has_content:
        input_type = "FULL_ARTICLE"
    elif has_description:
        input_type = "DESCRIPTION_OR_ABSTRACT_ONLY"
    else:
        input_type = "TITLE_ONLY"

    parts.insert(
        0,
        f"INPUT TYPE: {input_type}\n"
        "Respect the amount of evidence available in this input."
    )

    return "\n\n".join(parts)[:18000]

RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
}

RETRY_DELAYS = [5, 10, 20]


def get_error_status_code(error):
    for attribute in ("code", "status_code"):
        status_code = getattr(error, attribute, None)

        if isinstance(status_code, int):
            return status_code

    response = getattr(error, "response", None)

    if response is not None:
        status_code = getattr(response, "status_code", None)

        if isinstance(status_code, int):
            return status_code

    return None


def generate_with_retries(client, prompt):
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            return client.models.generate_content(
                model=get_gemini_model(),
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ArticleEnrichment,
                    temperature=0.2,
                ),
            )

        except Exception as error:
            status_code = get_error_status_code(error)

            is_retryable = (
                status_code in RETRYABLE_STATUS_CODES
            )

            if not is_retryable:
                raise

            if attempt == len(RETRY_DELAYS):
                raise

            delay = RETRY_DELAYS[attempt]

            print(
                f"Temporary Gemini error ({status_code}). "
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)


def enrich_article(article) -> ArticleEnrichment:
    """Generate and validate structured enrichment for one article."""

    article_text = prepare_article_text(article)

    prompt = f"""
You are the article intelligence system for SignalThread,
a technology and AI news briefing application.

Analyze the article below and return structured metadata.

Requirements:

1. SUMMARY
Write a concise, factual summary explaining the main announcement,
development, finding, or event. Do not add information absent
from the article.

2. TOPICS
Extract 1 to 8 specific topics.
Prefer meaningful categories such as LLMs, AI Agents,
Computer Vision, Robotics, Open Source AI, or Cloud Computing.
Avoid generic labels such as Technology or News.

3. ENTITIES
Extract up to 15 important named entities explicitly mentioned
in the article, such as companies, people, AI models, products,
organisations, and technologies.
Do not invent entities.

4. IMPORTANCE SCORE
Assign a score between 0.0 and 1.0.

Use this rubric:
- 0.0–0.2: Minor update, tutorial, or low-impact announcement.
- 0.2–0.4: Useful technical development with limited reach.
- 0.4–0.6: Meaningful product, research, or industry development.
- 0.6–0.8: Significant development likely to affect the AI/tech ecosystem.
- 0.8–1.0: Major breakthrough, industry-changing event, or exceptionally
  consequential announcement.

Judge importance based on significance, not writing style or article length.

If the article lacks enough information, be conservative.
Do not fabricate facts.


EVIDENCE AND INSUFFICIENT-INFORMATION RULES:

1. Use only information explicitly supported by the supplied article text.

2. Never invent:
   - Experimental results
   - Technical mechanisms
   - Research contributions
   - User reports
   - Company announcements
   - Performance improvements
   - Named entities

3. If the input contains only a title or very little information:
   - Write a short summary stating only what the title establishes.
   - Do not infer the underlying technical implementation.
   - Use only topics directly supported by the title.
   - Include only entities explicitly named in the title.
   - Assign a conservative importance score.

4. Do not treat a plausible interpretation as a verified fact.

5. Distinguish between an article's claims and independently
   established facts. You are summarizing the supplied source,
   not verifying its claims externally.

6. Prefer fewer accurate topics and entities over many speculative ones.


SOURCE EVIDENCE POLICY:

The input includes an INPUT TYPE classification.

FULL_ARTICLE:
Use the available article content. Summarize its main contribution
and important supporting details.

DESCRIPTION_OR_ABSTRACT_ONLY:
Summarize only the information contained in the description or
abstract. Do not imply that you have read the complete article.

TITLE_ONLY:
Do not infer technical details from the title.
Write a brief, cautious summary based only on the title.
Use only explicitly named entities and directly supported topics.
Assign a conservative importance score.

For every input type:
- Never fabricate facts, results, entities or claims.
- Prefer fewer accurate topics and entities over speculative ones.
- Distinguish the article's claims from independently verified facts.


TOPIC SELECTION RULES:

1. Identify the article's central subject before selecting topics.

2. Prefer specific, meaningful topics over broad umbrella categories.

3. Select topics based on the article's actual content, not its
   publisher, source, or general technology domain.

4. Do not automatically assign:
   - Open Source AI
   - LLMs
   - Machine Learning
   - Cloud Computing

5. Use these broad topics only when they are genuinely central
   to the article.

6. Prefer approximately 2-5 highly relevant topics.

7. Avoid redundant topics. For example, do not assign both
   "Speech Recognition" and "Audio Models" unless both provide
   distinct and useful classification value.

8. Topic labels should help a user discover related articles.
   Avoid labels that describe nearly every article in the dataset.

NUMERICAL ACCURACY RULES:
1. Preserve important numerical values and their units exactly.
2. Never drop magnitude suffixes such as B, M, K, GB, MB, or TB.
3. Preserve model parameter counts, memory sizes, percentages,
   benchmark results, and version numbers accurately.
4. You may expand an abbreviation when the meaning is identical
   (e.g. 180B to 180 billion), but never change its magnitude.
5. If a number or measurement is ambiguous, omit it rather than
   guessing.
6. Before returning the summary, cross-check every important
   numerical claim against the input.

TOPIC SELECTION RULES:
1. Identify the article's central subject before selecting topics.
2. Prefer specific, meaningful topics over broad umbrella categories.
3. Select topics based on the actual article content, not its publisher
   or general domain.
4. Do not automatically assign Open Source AI, LLMs,
   Machine Learning, or Cloud Computing.
5. Use broad topics only when genuinely central to the article.
6. Prefer approximately 2-5 highly relevant topics, but fewer are
   acceptable when the article has a narrow focus.
7. Avoid redundant topics unless they represent distinct concepts.
8. Topic labels should help users discover genuinely related articles.
9. Do not use topics merely because they describe the technology
   used in the article; prioritize what the article is about.   
10. Include at most one broad umbrella topic per article.
11. Do not include a broad topic if more specific topics already
    describe the article's subject adequately.
12. Never use Open Source AI merely because the article discusses
    software, models, or a Hugging Face project.

TOPIC VS ENTITY DISTINCTION:
- Topics represent concepts, technical domains, methods, or subject areas.
- Entities represent named organizations, companies, people, products,
  models, libraries, frameworks, and technologies.
- Do not use company or publisher names as topics.
- A named technology may be a topic only when it represents a
  broader technical concept, rather than merely naming a product.


ARTICLE:

{article_text}
"""

    client = get_gemini_client()

    # response = client.models.generate_content(
    #     model=get_gemini_model(),
    #     contents=prompt,
    #     config=types.GenerateContentConfig(
    #         response_mime_type="application/json",
    #         response_schema=ArticleEnrichment,
    #         temperature=0.2,
    #     ),
    # )
    
    response = generate_with_retries(client, prompt)

    if response.parsed is None:
        raise ValueError(
            "Gemini did not return a valid structured response."
        )

    
    return ArticleEnrichment.model_validate(response.parsed)
