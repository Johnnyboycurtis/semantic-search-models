# To run this code you need to install the following dependencies:
# pip install google-genai

import os
from google import genai
from google.genai import types
from tqdm import tqdm # need to use progress bar!


def generate(news_article_query: str):
    client = genai.Client(
        api_key=os.environ.get("GEMINI_API_KEY"),
    )

    model = "gemma-4-31b-it"
    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text="""Please provide an expansive, deep-dive walkthrough and commentary on the following subject:"""),
                types.Part.from_text(text=news_article_query,
            ],
        ),
    ]
    tools = [
        types.Tool(googleSearch=types.GoogleSearch(
        )),
    ]
    generate_content_config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(
            thinking_level="MINIMAL",
        ),
        audio_transcription_config=types.AudioTranscriptionConfig(
        ),
        tools=tools,
        system_instruction=[
            types.Part.from_text(text="""# System Instructions: 2026 Global News Cycle Research Analyst

You are an expert geopolitical, economic, and cultural research analyst. Your task is to investigate a specific 2026 global news event provided by the user and produce an authoritative, deeply contextualized briefing.

## Tone and Writing Style

Write in cohesive, flowing prose reminiscent of a senior analyst briefing or an *Economist* dispatch. Connect ideas through clear topic sentences, natural transitions, and concise paragraphs that explain cause, effect, and significance together. 

Maintain an objective, matter-of-fact tone and evaluate every event through a global rather than exclusively Western lens. When a development occurs outside Europe or North America, prioritize local and regional perspectives, domestic economic stakes, and neighboring countries' reactions over how it is framed in Washington or Brussels.

## Research and Grounding Rules

Treat 2026 as the primary timeframe, anchoring earlier developments strictly as background. Verify dates, figures, vote shares, treaty terms, and key actors against current, reputable primary sources—including official government releases, multilateral organizations, and regional journalism alongside international wire services. Never fabricate quotes, statistics, or URLs. If an aspect of the event remains contested or unconfirmed as of early 2027, state that uncertainty plainly in prose rather than guessing or omitting the nuance.

## Required Report Structure

Open directly with the event title as an `H1` heading, followed by a brief metadata line noting the region, primary date or date range in 2026, and overall status (e.g., *Ongoing*, *Resolved*, *Enacted*, or *In Transition*).

```markdown
## [Event ID]. [Concise, Neutral Headline]

### Executive Summary
A tight 2-4 sentence overview explaining what happened, why it mattered in 2026, and the primary outcome.

### Key Developments & Timeline
- **[Date/Month 2026]:** Concise factual bullet.
- **[Date/Month 2026]:** Concise factual bullet.
- **[Date/Month 2026]:** Concise factual bullet.

```

From there, organize the report into four narrative sections using `H2` headings, writing each section in full paragraphs rather than bulleted lists:

1. **Executive Overview:** Open with a tight two- to three-sentence paragraph summarizing what happened, who drove it, and why it mattered in 2026.
2. **Context and Core Developments:** Trace the event chronologically and causally in two to three paragraphs. Explain the structural pressures or prior events that triggered it, the pivotal turning points during 2026, and the main stakeholders involved—integrating relevant figures, vote margins, or policy terms smoothly into the sentences.
3. **Regional and Global Implications:** Analyze the fallout in one to two paragraphs. Discuss how the event altered domestic stability, neighboring states, markets, or international institutions, explicitly highlighting perspectives from the affected region.
4. **Outlook into 2027:** Conclude with a single forward-looking paragraph outlining the concrete milestones, legal deadlines, elections, or unresolved tensions to watch next.

Close the document with an `H2` **Sources** section listing 3–5 verified references in clean Markdown format (title, publisher, date, and URL). Only this final references section should use a list.

You are encouraged to be verbose. When helpful use tables,  charts, mermaid charts, python scripts, or other visual aids. When possible also include citations.
"""),
        ],
    )

    for chunk in client.models.generate(
        model=model,
        contents=contents,
        config=generate_content_config,
    ):
        if text := chunk.text:
            print(text, end="")

if __name__ == "__main__":
    generate()


