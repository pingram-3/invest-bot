from pyexpat import model

from analyze import *
from database import *
from watchlist import *
import os
from dotenv import load_dotenv
from discord.ext import commands
from discord import app_commands
from anthropic.types.beta import BetaWebSearchTool20250305Param
from langchain_core.messages import HumanMessage, AIMessage


load_dotenv()

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents)

SYSTEM_PROMPT = """
You are an expert financial analyst. Answer questions about stocks, markets,
and investing with detailed explanations and data-backed insights.
Feel free to use web search to find recent news and information.
"""


def build_model():
    model = ChatAnthropic(
        model="claude-haiku-4-5-20251001",
        max_tokens=2048,
        model_kwargs={"system": SYSTEM_PROMPT},
    )
    search_tool = BetaWebSearchTool20250305Param(
        name="web_search",
        type="web_search_20250305",
        max_uses=3,
    )
    return model.bind_tools([search_tool])


watchlist_group = app_commands.Group(
    name="watchlist", description="Manage your watchlists"
)


YOUR_SERVER_ID = int(os.environ["YOUR_SERVER_ID"])


@bot.event
async def on_ready():
    await init_db()
    guild = discord.Object(id=YOUR_SERVER_ID)
    bot.tree.clear_commands(guild=None)
    await bot.tree.sync()
    bot.tree.add_command(watchlist_group, guild=guild)
    bot.tree.add_command(analyze, guild=guild)
    bot.tree.add_command(ask, guild=guild)
    await bot.tree.sync(guild=guild)
    print(f"Logged in as {bot.user}")


@watchlist_group.command(name="create", description="Create a new watchlist")
async def watchlist_create(interaction: discord.Interaction, name: str):
    error = await create_watchlist(str(interaction.user.id), name)
    if error:
        await interaction.response.send_message(error)
        return
    await interaction.response.send_message(f"Watchlist **{name}** created!")


@watchlist_group.command(name="delete", description="Delete a watchlist")
async def watchlist_delete(interaction: discord.Interaction, name: str):
    error = await delete_watchlist(str(interaction.user.id), name)
    if error:
        await interaction.response.send_message(error)
        return
    await interaction.response.send_message(f"Watchlist **{name}** deleted!")


@watchlist_group.command(name="add", description="Add a ticker to a watchlist")
async def watchlist_add(interaction: discord.Interaction, name: str, ticker: str):
    error = await add_ticker(str(interaction.user.id), name, ticker)
    if error:
        await interaction.response.send_message(error)
        return
    await interaction.response.send_message(
        f"Ticker **{ticker.upper()}** added to watchlist **{name}**!"
    )


@watchlist_group.command(name="view", description="View tickers in a watchlist")
async def watchlist_view(interaction: discord.Interaction, name: str):
    tickers = await get_watchlist(str(interaction.user.id), name)
    await interaction.response.defer(thinking=True)
    try:
        result = await format_watchlist(name, tickers)
        await interaction.followup.send(
            embed=result, view=AnalyzeWatchlistView(name, tickers)
        )
    except Exception as e:
        await interaction.followup.send(f"Error analyzing watchlist **{name}**: {e}")


@watchlist_group.command(name="list", description="List all your watchlists")
async def watchlist_list(interaction: discord.Interaction):
    watchlists = await get_all_watchlists(str(interaction.user.id))
    if not watchlists:
        await interaction.response.send_message("You have no watchlists.")
        return
    await interaction.response.send_message(
        f"Your watchlists: {', '.join(w['name'] for w in watchlists)}"
    )


@watchlist_group.command(name="remove", description="Remove a ticker from a watchlist")
async def watchlist_remove(interaction: discord.Interaction, name: str, ticker: str):
    error = await remove_ticker(str(interaction.user.id), name, ticker)
    if error:
        await interaction.response.send_message(error)
        return
    await interaction.response.send_message(
        f"Ticker **{ticker.upper()}** removed from watchlist **{name}**!"
    )


@bot.tree.command(name="analyze", description="Analyze a stock ticker")
async def analyze(interaction: discord.Interaction, ticker: str):
    await interaction.response.defer(thinking=True)
    try:
        result = await analyze_ticker_workflow(ticker)
        await interaction.followup.send(embed=result)
    except Exception as e:
        await interaction.followup.send(f"Error analyzing {ticker}: {e}")


@bot.tree.command(name="ask", description="Ask a question about investing")
async def ask(interaction: discord.Interaction, question: str):
    await interaction.response.defer(thinking=True)
    try:
        model = build_model()
        answer = await model.ainvoke([HumanMessage(content=question)])
        if isinstance(answer.content, str):
            text = answer.content
        else:
            text = " ".join(
                block["text"]
                for block in answer.content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        if len(text) > 4096:
            text = text[:4093] + "..."
        embed = discord.Embed(
            title=question[:256], description=text, color=discord.Color.blue()
        )
        thread_message = await interaction.followup.send(embed=embed, wait=True)
        fetched = await interaction.channel.fetch_message(thread_message.id)
        await fetched.create_thread(name=question[:100])
    except Exception as e:
        await interaction.followup.send(f"Error: {e}")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if not isinstance(message.channel, discord.Thread):
        return
    # only respond in threads created by the bot's /ask command
    starter = message.channel.starter_message or await message.channel.fetch_message(
        message.channel.id
    )
    if starter and starter.author != bot.user:
        return

    async with message.channel.typing():
        try:
            history = []
            async for msg in message.channel.history(limit=50, oldest_first=True):
                if msg.author == bot.user:
                    # extract text from embed if present
                    content = msg.embeds[0].description if msg.embeds else msg.content
                    history.append(AIMessage(content=content or ""))
                else:
                    history.append(HumanMessage(content=msg.content))

            model = build_model()
            answer = await model.ainvoke(history)
            if isinstance(answer.content, str):
                text = answer.content
            else:
                text = " ".join(
                    block["text"]
                    for block in answer.content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            if len(text) > 4096:
                text = text[:4093] + "..."
            embed = discord.Embed(description=text, color=discord.Color.blue())
            await message.reply(embed=embed)
        except Exception as e:
            await message.reply(f"Error: {e}")


if __name__ == "__main__":
    bot.run(os.environ["DISCORD_TOKEN"])
