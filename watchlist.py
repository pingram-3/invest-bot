import yfinance as yf
import discord
from typing_extensions import TypedDict
from langgraph.graph import START, StateGraph
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field


class AnalyzeWatchlistView(discord.ui.View):
    def __init__(self, watchlist_name: str, tickers: list[str]):
        super().__init__()
        self.watchlist_name = watchlist_name
        self.tickers = tickers

    @discord.ui.button(label="Latest News", style=discord.ButtonStyle.primary)
    async def analyze(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ):
        await interaction.response.defer(thinking=True)
        try:
            valid_tickers = []
            invalid_tickers = []
            for ticker in self.tickers:
                data = await fetch_market_data(ticker)
                if data is None:
                    invalid_tickers.append(ticker)
                else:
                    valid_tickers.append(ticker)

            if not valid_tickers:
                await interaction.followup.send(
                    "No valid tickers found in this watchlist."
                )
                return

            if invalid_tickers:
                await interaction.followup.send(
                    f"Skipping invalid tickers: {', '.join(invalid_tickers)}"
                )

            batches = [
                valid_tickers[i : i + 2] for i in range(0, len(valid_tickers), 2)
            ]
            total_pages = len(batches)
            view = PaginatedNewsView(self.watchlist_name, batches, total_pages)
            first_embed = await view.fetch_page(0)
            await interaction.followup.send(embed=first_embed, view=view)
        except Exception as e:
            await interaction.followup.send(
                f"Error fetching news for watchlist **{self.watchlist_name}**: {e}"
            )


class PaginatedNewsView(discord.ui.View):
    def __init__(self, watchlist_name: str, batches: list[list[str]], total_pages: int):
        super().__init__()
        self.watchlist_name = watchlist_name
        self.batches = batches
        self.total_pages = total_pages
        self.current = 0
        self.cache = {}

    async def fetch_page(self, page: int) -> discord.Embed:
        if page in self.cache:
            return self.cache[page]
        embed = await analyze_watchlist_workflow(
            self.watchlist_name, self.batches[page], page, self.total_pages
        )
        self.cache[page] = embed
        return embed

    @discord.ui.button(label="◀", style=discord.ButtonStyle.secondary)
    async def previous(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ):
        self.current = max(0, self.current - 1)
        loading = discord.Embed(
            title="Loading...",
            description="Fetching news, please wait.",
            color=discord.Color.yellow(),
        )
        await interaction.response.edit_message(embed=loading)
        embed = await self.fetch_page(self.current)
        await interaction.edit_original_response(embed=embed)

    @discord.ui.button(label="▶", style=discord.ButtonStyle.secondary)
    async def next(self, interaction: discord.Interaction, button: discord.ui.Button):
        self.current = min(self.total_pages - 1, self.current + 1)
        loading = discord.Embed(
            title="Loading...",
            description="Fetching news, please wait.",
            color=discord.Color.yellow(),
        )
        await interaction.response.edit_message(embed=loading)
        embed = await self.fetch_page(self.current)
        await interaction.edit_original_response(embed=embed)


class StockAnalysis(BaseModel):
    # key_changes: list[str] = Field(
    #     description="List of 3-4 short strings describing recent changes both good and bad, e.g. ['Price drop due to earnings miss', 'New product launch', 'Regulatory investigation', 'Strong earnings from competitor']"
    # )
    key_articles: list[str] = Field(
        description="List of 2-3 shortened article titles whose articles describe recent changes both good and bad e.g. ['Amazon leads Mag 7 rally', 'Apple earnings beat, but supply chain concerns remain', 'Google faces regulatory scrutiny in EU']"
    )
    summary: str = Field(
        description="A an aggresively compressed 1 sentence description of how specific the news is, e.g. 3 articles (sector + macro + competitor) based on the articles you chose above"
    )
    tone: str = Field(
        description="Overall tone of the news, one of: Positive, Negative, Mixed based on the articles you chose above"
    )
    main_theme: str = Field(
        description="An aggresively compressed theme (~4-6 words) of the news, e.g. 'AI infrastructure + valuation uncertainty' based on the articles you chose above"
    )
    takeaway: str = Field(
        description="A concise 1-2 sentence summary (~15 to 20 words) of the key takeaway for investors based on the articles you chose above"
    )
    relevance: str = Field(
        description="An aggresively compressed ranking of how important the news is for the stock, e.g 'Low (mostly sector news), High (company-specific catalyst), etc.' based on the articles you chose above"
    )
    article_links: list[str] = Field(
        description="News article link related to the key changes based on the articles you chose above"
    )


class State(TypedDict):
    tickers: list[str]
    watchlist_name: str
    news: list[str]
    answer: list[StockAnalysis]


async def analyze_watchlist_workflow(
    watchlist_name: str, tickers: list[str], page: int, total_pages: int
):
    graph_builder = StateGraph(State)
    graph_builder.add_node("fetch_news", fetch_news)
    graph_builder.add_node("generate", generate)
    graph_builder.add_edge(START, "fetch_news")
    graph_builder.add_edge("fetch_news", "generate")
    graph = graph_builder.compile()
    initial_state: State = {
        "tickers": tickers,
        "watchlist_name": watchlist_name,
        "news": [],
        "answer": [],
    }
    final_state = await graph.ainvoke(initial_state)
    return format_answer(final_state, page, total_pages)


async def fetch_news(state: State) -> State:
    for ticker in state["tickers"]:
        stock = yf.Ticker(ticker)
        articles = stock.news
        news_str = "\n\n".join(
            f"{a.get('content', {}).get('title', 'N/A')}\n{a.get('content', {}).get('canonicalUrl', {}).get('url', 'N/A')}\n"
            for a in articles[:5]
        )
        state["news"].append(f"News for {ticker.upper()}:\n{news_str}")
    return state


async def generate(state: State) -> State:
    model = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        max_tokens=2048,
    ).with_structured_output(StockAnalysis)

    for i, ticker in enumerate(state["tickers"]):
        prompt = f"Analyze {ticker} based on this data:\n{state['news'][i]}"
        answer: StockAnalysis = await model.ainvoke(prompt)
        state["answer"].append(answer)
    return state


def format_answer(state: State, page: int, total_pages: int) -> discord.Embed:
    title = f"Latest news for watchlist **{state['watchlist_name']}** ({page + 1}/{total_pages})"
    embed = discord.Embed(title=title, color=discord.Color.blue())
    for ticker, answer in zip(state["tickers"], state["answer"]):
        formatted = "\n\n".join(
            f"• {c} ({link})" if link else f"• {c}"
            for c, link in zip(answer.key_articles, answer.article_links)
        )
        embed.add_field(
            name=" " + ticker.upper(),
            value=f"**Tone:** {answer.tone} | **Relevance:** {answer.relevance}\n**Theme:** {answer.main_theme}\n**Summary:** {answer.summary}\n\n**Takeaway:** {answer.takeaway}",
            inline=False,
        )
        embed.add_field(name=" ", value=formatted, inline=False)
        embed.add_field(name=" ", value="━━━━━━━━━━", inline=False)
    return embed


async def fetch_market_data(ticker: str) -> dict:
    stock = yf.Ticker(ticker)
    fi = stock.fast_info
    if fi.last_price is None:
        return None
    return {
        "price": fi.last_price,
        "prev_close": fi.previous_close,
        "market_cap": fi.market_cap,
        "week_52_high": fi.year_high,
        "week_52_low": fi.year_low,
    }


async def format_watchlist(name: str, tickers: list[str]) -> discord.Embed:
    embed = discord.Embed(title=f"Watchlist: {name}", color=discord.Color.blue())

    for ticker in tickers:
        data = await fetch_market_data(ticker)
        if data is None:
            embed.add_field(
                name=ticker.upper(), value="Could not fetch data.", inline=False
            )
            continue
        change_pct = ((data["price"] - data["prev_close"]) / data["prev_close"]) * 100
        arrow = "▲" if change_pct >= 0 else "▼"
        market_cap = f"${data['market_cap']:,}" if data["market_cap"] is not None else "N/A"
        week_high = f"${data['week_52_high']:.2f}" if data["week_52_high"] is not None else "N/A"
        week_low = f"${data['week_52_low']:.2f}" if data["week_52_low"] is not None else "N/A"
        embed.add_field(
            name=ticker.upper(),
            value=f"Price: ${data['price']:.2f}\nChange: {arrow} {change_pct:.2f}%\nMarket Cap: {market_cap}\n52 Week High: {week_high}\n52 Week Low: {week_low}\n",
            inline=False,
        )

    return embed
