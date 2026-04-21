# InvestBot

A Discord bot that uses generative AI to provide real-time stock analysis, news, and personal watchlist management.

---

## Features

### `/analyze <ticker>`
Runs a full AI-powered analysis on any stock or ETF. Fetches live market data and recent news via yfinance, then uses Claude (Haiku) to generate a verdict, price target, sentiment, key risks/catalysts, and curated positive/negative articles.

![description](screenshots/analyze.png)

---

### `/watchlist`
Personal watchlist management backed by a SQLite database. Each user can maintain up to 5 named watchlists with up to 20 tickers each.

- `create` / `delete` — manage watchlists
- `add` / `remove` — manage tickers
- `view` — displays live market metrics (price, % change, market cap, 52W high/low) for every ticker in a list
- `list` — shows all watchlists

![description](screenshots/watchlist.png)

A **Latest News** button on the view embed triggers a paginated AI news digest — fetching and summarizing recent articles per ticker on demand, one page at a time.

![description](screenshots/latestnews-1.png)
![description](screenshots/latestnews-2.png)

---

### `/ask <question>`
Ask any investing question. Opens a Discord thread for follow-up questions, maintaining full conversation context. Uses Claude with web search to answer with up-to-date information.

![description](screenshots/ask.png)

---

## Stack

- **Discord.py** — bot framework
- **LangChain + LangGraph** — AI pipeline orchestration
- **Anthropic Claude** — LLM (claude-haiku-4-5)
- **yfinance** — market data and news
- **aiosqlite** — async SQLite for watchlist persistence
