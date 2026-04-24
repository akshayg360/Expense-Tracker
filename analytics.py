import pandas as pd

from db import connect


def format_inr(amount: float) -> str:
    """Format amount in Indian short notation: ₹X, ₹X.XK, ₹X.XL, ₹X.XCr."""
    if amount is None or pd.isna(amount):
        return "₹0"
    a = float(amount)
    sign = "-" if a < 0 else ""
    v = abs(a)
    if v < 1_000:
        return f"{sign}₹{v:,.0f}"
    if v < 1_00_000:
        return f"{sign}₹{v / 1_000:.2f}K"
    if v < 1_00_00_000:
        return f"{sign}₹{v / 1_00_000:.2f}L"
    return f"{sign}₹{v / 1_00_00_000:.2f}Cr"


def load_transactions() -> pd.DataFrame:
    with connect() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM transactions", conn, parse_dates=["date"]
        )
    if not df.empty:
        df["month"] = df["date"].dt.to_period("M").astype(str)
        df["year"] = df["date"].dt.year.astype(str)
    return df


def _expense_mask(df: pd.DataFrame) -> pd.Series:
    """True for real expenses: debit, not investment, not self-transfer."""
    return (
        (df["type"] == "debit")
        & (df["is_investment"] == 0)
        & (df["category"] != "Transfer")
    )


def _income_mask(df: pd.DataFrame) -> pd.Series:
    """True for real income: credit rows explicitly tagged as Income.

    We require the exact 'Income' category (not just 'any non-Transfer credit')
    so that stock / mutual-fund sell-credits — which are already netted out in
    the Investments total via debit − credit — aren't also double-counted as
    income. Refunds that Claude correctly routes to category='Income' still
    count; miscategorised credits in other categories are ignored (they're
    small and would inflate the income total)."""
    return (df["type"] == "credit") & (df["category"] == "Income")


def _invest_net_by(df: pd.DataFrame, group_col: str | None = None) -> pd.Series | float:
    """Net investment = sum(debit) − sum(credit), over rows flagged is_investment.

    If group_col is None, returns a scalar; otherwise a Series indexed by that column."""
    invest = df[df["is_investment"] == 1]
    if group_col is None:
        debit = invest[invest["type"] == "debit"]["amount"].sum()
        credit = invest[invest["type"] == "credit"]["amount"].sum()
        return float(debit - credit)
    debit = invest[invest["type"] == "debit"].groupby(group_col)["amount"].sum()
    credit = invest[invest["type"] == "credit"].groupby(group_col)["amount"].sum()
    idx = debit.index.union(credit.index)
    return debit.reindex(idx, fill_value=0) - credit.reindex(idx, fill_value=0)


def summary(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {
            "total_expense": 0.0,
            "total_income": 0.0,
            "total_investment": 0.0,
            "total_bills": 0.0,
        }
    return {
        "total_expense": float(df[_expense_mask(df)]["amount"].sum()),
        "total_income": float(df[_income_mask(df)]["amount"].sum()),
        "total_investment": _invest_net_by(df),
        "total_bills": float(df[df["is_bill"] == 1]["amount"].sum()),
    }


def monthly_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["month", "expense", "income", "investment"])
    expense = df[_expense_mask(df)].groupby("month")["amount"].sum()
    income = df[_income_mask(df)].groupby("month")["amount"].sum()
    investment = _invest_net_by(df, "month")
    result = (
        pd.DataFrame({"expense": expense, "income": income, "investment": investment})
        .fillna(0)
        .reset_index()
        .sort_values("month")
    )
    return result


def yearly_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["year", "expense", "income", "investment"])
    expense = df[_expense_mask(df)].groupby("year")["amount"].sum()
    income = df[_income_mask(df)].groupby("year")["amount"].sum()
    investment = _invest_net_by(df, "year")
    return (
        pd.DataFrame({"expense": expense, "income": income, "investment": investment})
        .fillna(0)
        .reset_index()
        .sort_values("year")
    )


def category_trend(df: pd.DataFrame, freq: str = "month") -> pd.DataFrame:
    """Net (debit − credit) per category per period. freq in {'month', 'year'}.
    Columns: period, category, amount. Excludes self-transfers and Income
    (Income is mostly credits and would show as negative values)."""
    if df.empty:
        return pd.DataFrame(columns=["period", "category", "amount"])
    excluded = {"Transfer", "Income"}
    relevant = df[~df["category"].isin(excluded)].copy()
    if relevant.empty:
        return pd.DataFrame(columns=["period", "category", "amount"])
    period_col = "year" if freq == "year" else "month"
    debit = (
        relevant[relevant["type"] == "debit"]
        .groupby([period_col, "category"])["amount"]
        .sum()
    )
    credit = (
        relevant[relevant["type"] == "credit"]
        .groupby([period_col, "category"])["amount"]
        .sum()
    )
    net = debit.sub(credit, fill_value=0)
    return (
        net.reset_index(name="amount")
        .rename(columns={period_col: "period"})
        .sort_values(["period", "category"])
    )


SALARY_KEYWORDS = (
    "exxonmobil",
    "exxon mobil",
    "zero to 1",
    "zeroto1",
    "zerotoone",
    "zt1",
    "salary",
)

DIVIDEND_INTEREST_KEYWORDS = (
    "dividend",
    "dvd",
    "interest",
    "int cr",
    "int credit",
    "int.cr",
    "saving int",
    "fd int",
    "rd int",
)


def income_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Split total income into Salary / Dividend & Interest / Other buckets
    by matching description keywords. Each row is assigned to the FIRST bucket
    that matches (Salary → Dividend/Interest → Other) so no double-counting.
    Returns DataFrame with columns [bucket, amount]."""
    if df.empty:
        return pd.DataFrame(columns=["bucket", "amount"])
    income = df[_income_mask(df)]
    if income.empty:
        return pd.DataFrame(columns=["bucket", "amount"])
    desc_lower = income["description"].str.lower()

    def bucket_of(d: str) -> str:
        if any(kw in d for kw in SALARY_KEYWORDS):
            return "Salary"
        if any(kw in d for kw in DIVIDEND_INTEREST_KEYWORDS):
            return "Dividend & Interest"
        return "Other"

    buckets = desc_lower.apply(bucket_of)
    sums = income.groupby(buckets)["amount"].sum()
    order = ["Salary", "Dividend & Interest", "Other"]
    return pd.DataFrame(
        [{"bucket": b, "amount": float(sums.get(b, 0.0))} for b in order]
    )


def expense_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Top 2 meaningful expense categories by spend, plus an 'Other' bucket for
    everything else. The literal category 'Other' (Claude's uncategorised
    bucket) is always rolled into 'Other' so it doesn't shadow a top slot and
    produce two rows with the same label. Returns [bucket, amount]."""
    if df.empty:
        return pd.DataFrame(columns=["bucket", "amount"])
    expenses = df[_expense_mask(df)]
    if expenses.empty:
        return pd.DataFrame(columns=["bucket", "amount"])
    by_cat = (
        expenses.groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
    )
    top_rows: list[dict] = []
    top_names: set[str] = set()
    for name, amt in by_cat.items():
        if name == "Other":
            continue
        top_rows.append({"bucket": name, "amount": float(amt)})
        top_names.add(name)
        if len(top_rows) == 2:
            break
    rest = float(sum(amt for name, amt in by_cat.items() if name not in top_names))
    if rest > 0:
        top_rows.append({"bucket": "Other", "amount": rest})
    return pd.DataFrame(top_rows)


def other_investment_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Individual transactions that roll into the 'Other' investment bucket,
    i.e. is_investment=1 AND category='Other'. Useful for the user to verify
    what's inside the catch-all investment bucket."""
    if df.empty:
        return pd.DataFrame(
            columns=["date", "description", "amount", "type", "bank_name"]
        )
    mask = (df["is_investment"] == 1) & (df["category"] == "Other")
    return (
        df[mask][["date", "description", "amount", "type", "bank_name"]]
        .sort_values("date", ascending=False)
        .reset_index(drop=True)
    )


def investments_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Net (debit − credit) per investment category. Columns: category, amount."""
    if df.empty:
        return pd.DataFrame(columns=["category", "amount"])
    invest = df[df["is_investment"] == 1]
    if invest.empty:
        return pd.DataFrame(columns=["category", "amount"])
    debit = invest[invest["type"] == "debit"].groupby("category")["amount"].sum()
    credit = invest[invest["type"] == "credit"].groupby("category")["amount"].sum()
    idx = debit.index.union(credit.index)
    net = debit.reindex(idx, fill_value=0) - credit.reindex(idx, fill_value=0)
    return (
        pd.DataFrame({"category": net.index, "amount": net.values})
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )


def category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["category", "amount"])
    expenses = df[_expense_mask(df)]
    return (
        expenses.groupby("category")["amount"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )


def category_by_month(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table of expenses: rows=category, columns=month + Total + Avg/Month.

    Last row is a Total across categories. Excludes investments and self-transfers."""
    if df.empty:
        return pd.DataFrame()
    expenses = df[_expense_mask(df)]
    if expenses.empty:
        return pd.DataFrame()
    pivot = expenses.pivot_table(
        index="category",
        columns="month",
        values="amount",
        aggfunc="sum",
        fill_value=0.0,
    ).sort_index()
    num_months = pivot.shape[1]
    pivot["Total"] = pivot.sum(axis=1)
    pivot["Avg/Month"] = pivot["Total"] / num_months
    pivot = pivot.sort_values("Total", ascending=False)
    total_row = pivot.sum(axis=0)
    total_row["Avg/Month"] = total_row["Total"] / num_months
    pivot.loc["Total"] = total_row
    return pivot


def bills(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=["date", "description", "category", "amount", "bank_name"]
        )
    return (
        df[df["is_bill"] == 1][
            ["date", "description", "category", "amount", "bank_name"]
        ]
        .sort_values("date", ascending=False)
        .reset_index(drop=True)
    )


def by_bank(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate expense and income per bank, collapsing any per-account
    variations (e.g. different casings of the holder's name like
    'AKSHAY GUPTA' vs 'Akshay Gupta' map to the same bank)."""
    if df.empty:
        return pd.DataFrame(columns=["bank_name", "expense", "income"])
    expense = df[_expense_mask(df)].groupby("bank_name")["amount"].sum()
    income = df[_income_mask(df)].groupby("bank_name")["amount"].sum()
    return (
        pd.DataFrame({"expense": expense, "income": income})
        .fillna(0)
        .reset_index()
        .sort_values("expense", ascending=False)
        .reset_index(drop=True)
    )
