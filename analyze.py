from langchain_anthropic import ChatAnthropic
import yfinance as yf
from typing_extensions import TypedDict
from langgraph.graph import START, StateGraph
import discord
from pydantic import BaseModel, Field


class Article(BaseModel):
    title: str = Field(description="Article headline, copied exactly as provided in the input data")
    summary: str = Field(description="1-2 sentence summary of the article")


class StockAnalysis(BaseModel):
    verdict: str = Field(description="One of: Strong Buy, Buy, Hold, Sell, Strong Sell")
    price_target: str = Field(description="Analyst price target, e.g. '$750'")
    sentiment: str = Field(description="One of: Bullish, Neutral, Bearish")
    key_risks: list[str] = Field(
        description="List of 2-4 short risk strings, e.g. ['Regulatory pressure', 'High valuation']"
    )
    key_catalysts: list[str] = Field(
        description="List of 2-4 short catalyst strings, e.g. ['AI expansion', 'Strong earnings']"
    )
    key_changes: list[str] = Field(
        description="List of 2-3 short strings describing recent changes, e.g. ['Earnings beat', 'New product launch', 'New partnership']"
    )
    positive_articles: list[Article] = Field(
        description="2-3 news articles in favor of the asset "
    )
    negative_articles: list[Article] = Field(
        description="2-3 news articles not in favor of the asset"
    )
    summary: str = Field(description="2-3 sentence investment summary")


class State(TypedDict):
    ticker: str
    market_data: dict
    news: str
    raw_articles: list
    context: str
    answer: StockAnalysis


async def analyze_ticker_workflow(ticker: str):
    graph_builder = StateGraph(State)
    graph_builder.add_node("fetch_market_data", fetch_market_data)
    graph_builder.add_node("fetch_news", fetch_news)
    graph_builder.add_node("merge", merge)
    graph_builder.add_node("generate", generate)

    graph_builder.add_edge(START, "fetch_market_data")
    graph_builder.add_edge(START, "fetch_news")
    graph_builder.add_edge("fetch_market_data", "merge")
    graph_builder.add_edge("fetch_news", "merge")
    graph_builder.add_edge("merge", "generate")

    graph = graph_builder.compile()
    initial_state: State = {
        "ticker": ticker,
        "raw_articles": [],
        "context": "",
        "answer": "",
    }

    final_state = await graph.ainvoke(initial_state)
    return format_summary(final_state["answer"], ticker, final_state["raw_articles"])


async def fetch_market_data(state: State) -> State:
    ticker = state["ticker"]
    stock = yf.Ticker(ticker)
    market_data = stock.info
    return {
        "market_data": market_data,
    }


async def fetch_news(state: State) -> State:
    ticker = state["ticker"]
    articles = yf.Ticker(ticker).news[:10]
    news = "\n\n".join(
        f"Title: {a.get('content', {}).get('title', 'N/A')}\n"
        f"Summary: {a.get('content', {}).get('summary', 'N/A')}"
        for a in articles
    )
    return {"news": news, "raw_articles": articles}


async def merge(state: State) -> State:
    context = f"Stock info: {state['market_data']}\nRecent news: {state['news']}"
    return {"context": context}


async def generate(state: State) -> State:
    model = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        max_tokens=2048,
    ).with_structured_output(StockAnalysis, method="json_mode")

    prompt = (
        f"Analyze {state['ticker']} based on this data:\n{state['context']}\n\n"
        f"For article titles, copy them exactly as they appear in the provided news data. Do not paraphrase or rewrite titles. "
        f"Respond with valid JSON only. All list fields must be JSON arrays, not strings."
    )
    answer: StockAnalysis = await model.ainvoke(prompt)
    return {"answer": answer}


def format_summary(answer: StockAnalysis, ticker: str, raw_articles: list) -> discord.Embed:
    embed = discord.Embed(
        title=f"Analysis: {ticker.upper()}", color=discord.Color.blue()
    )
    embed.add_field(name="Verdict", value=answer.verdict, inline=True)
    embed.add_field(name="Price Target", value=answer.price_target, inline=True)
    embed.add_field(name="Sentiment", value=answer.sentiment, inline=True)
    embed.add_field(
        name="Key Risks",
        value="\n".join(f"• {r}" for r in answer.key_risks),
        inline=False,
    )
    embed.add_field(
        name="Key Catalysts",
        value="\n".join(f"• {c}" for c in answer.key_catalysts),
        inline=False,
    )
    embed.add_field(
        name="Key Changes",
        value="\n".join(f"• {c}" for c in answer.key_changes) + "\n\u200b",
        inline=False,
    )
    url_lookup = {
        a.get("content", {}).get("title", ""): a.get("content", {}).get("canonicalUrl", {}).get("url", "")
        for a in raw_articles
    }

    def find_url(title: str) -> str:
        if title in url_lookup:
            return url_lookup[title]
        title_lower = title.lower()
        for raw_title, url in url_lookup.items():
            raw_lower = raw_title.lower()
            if title_lower[:40] in raw_lower or raw_lower[:40] in title_lower:
                return url
            # match on significant words (4+ chars)
            words = [w for w in title_lower.split() if len(w) >= 4]
            if words and sum(1 for w in words if w in raw_lower) >= len(words) * 0.6:
                return url
        return ""

    embed.add_field(name="📈 Positive Articles", value="", inline=False)
    for a in answer.positive_articles:
        link = find_url(a.title)
        embed.add_field(name=a.title, value=f"{a.summary}\n<{link}>" if link else a.summary, inline=False)
    embed.add_field(name="\u200b", value="", inline=False)
    embed.add_field(name="📉 Negative Articles", value="", inline=False)
    for a in answer.negative_articles:
        link = find_url(a.title)
        embed.add_field(name=a.title, value=f"{a.summary}\n<{link}>" if link else a.summary, inline=False)
    embed.add_field(name="\u200b", value="", inline=False)
    embed.add_field(name="Summary", value=answer.summary, inline=False)

    return embed
