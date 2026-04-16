import aiosqlite


async def init_db():
    async with aiosqlite.connect("watchlists.db") as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlists (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, name)
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlist_tickers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                watchlist_id INTEGER NOT NULL REFERENCES watchlists(id),
                ticker TEXT NOT NULL,
                added_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(watchlist_id, ticker)
            )
            """
        )

        await db.commit()


async def create_watchlist(user_id: str, name: str):
    async with aiosqlite.connect("watchlists.db") as db:
        cursor = await db.execute(
            "SELECT COUNT(*) FROM watchlists WHERE user_id = ?", (user_id,)
        )
        row = await cursor.fetchone()
        count = row[0]
        if count >= 5:
            return "You have reached the maximum of 5 watchlists."

        await db.execute(
            "INSERT INTO watchlists (user_id, name) VALUES (?, ?)", (user_id, name)
        )
        await db.commit()
        return None  # success


async def delete_watchlist(user_id: str, name: str):
    async with aiosqlite.connect("watchlists.db") as db:
        cursor = await db.execute(
            "SELECT id FROM watchlists WHERE user_id = ? AND name = ?", (user_id, name)
        )

        row = await cursor.fetchone()
        if row is None:
            return "Watchlist not found."

        await db.execute(
            "DELETE FROM watchlist_tickers WHERE watchlist_id = ?", (row[0],)
        )
        await db.execute("DELETE FROM watchlists WHERE id = ?", (row[0],))

        await db.commit()
        return None  # success


async def add_ticker(user_id: str, name: str, ticker: str):
    async with aiosqlite.connect("watchlists.db") as db:
        cursor = await db.execute(
            "SELECT id FROM watchlists WHERE user_id = ? AND name = ?", (user_id, name)
        )

        row = await cursor.fetchone()
        if row is None:
            return "Watchlist not found."
        watchlist_id = row[0]

        # Count how many tickers are in this watchlist
        cursor = await db.execute(
            "SELECT COUNT(*) FROM watchlist_tickers WHERE watchlist_id = ?",
            (watchlist_id,),
        )
        row = await cursor.fetchone()
        count = row[0]
        if count >= 20:
            return "This watchlist has reached the maximum of 20 tickers."

        # Insert the ticker into watchlist_tickers
        try:
            await db.execute(
                "INSERT INTO watchlist_tickers (watchlist_id, ticker) VALUES (?, ?)",
                (watchlist_id, ticker.upper()),
            )
            await db.commit()
            return None  # success
        except aiosqlite.IntegrityError:
            return "This ticker is already in the watchlist."


async def get_all_watchlists(user_id: str):
    async with aiosqlite.connect("watchlists.db") as db:
        cursor = await db.execute(
            "SELECT id, name FROM watchlists WHERE user_id = ?", (user_id,)
        )
        watchlists = await cursor.fetchall()

        result = []
        for watchlist_id, name in watchlists:
            cursor = await db.execute(
                "SELECT ticker FROM watchlist_tickers WHERE watchlist_id = ?",
                (watchlist_id,),
            )
            tickers = await cursor.fetchall()
            result.append({"name": name, "tickers": [t[0] for t in tickers]})

        return result


async def get_watchlist(user_id: str, name: str):
    async with aiosqlite.connect("watchlists.db") as db:
        cursor = await db.execute(
            """
                SELECT ticker FROM watchlist_tickers
                JOIN watchlists ON watchlist_tickers.watchlist_id = watchlists.id
                WHERE watchlists.user_id = ? AND watchlists.name = ?
            """,
            (user_id, name),
        )
        tickers = await cursor.fetchall()
        return [t[0] for t in tickers]


async def remove_ticker(user_id: str, name: str, ticker: str):
    async with aiosqlite.connect("watchlists.db") as db:
        cursor = await db.execute(
            "SELECT id FROM watchlists WHERE user_id = ? AND name = ?", (user_id, name)
        )

        row = await cursor.fetchone()
        if row is None:
            return "Watchlist not found."
        watchlist_id = row[0]

        await db.execute(
            "DELETE FROM watchlist_tickers WHERE watchlist_id = ? AND ticker = ?",
            (watchlist_id, ticker.upper()),
        )

        if db.total_changes == 0:
            return "Ticker not found in the watchlist."
        await db.commit()

        return None  # success
