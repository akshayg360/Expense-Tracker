import json
from typing import Any, Callable

import anthropic

MODEL = "claude-sonnet-4-6"

SYSTEM_PROMPT = """You extract structured transaction data from Indian bank statement text (HDFC, SBI, Kotak).

General rules:
1. Identify the bank name and the account holder's name from the statement header.
2. Identify the account type (Savings / Current / Credit Card) and the statement period.
3. Extract EVERY transaction — do NOT skip any rows. Pay equal attention to credits and debits — credits include refunds, salary, interest, and (critically) money received from brokers like Upstox / Zerodha / Groww when stocks or mutual fund units are sold. Missing a single credit silently inflates the user's investment totals, so completeness on credits is non-negotiable. For each transaction output: date (YYYY-MM-DD), description (cleaned merchant/narration), amount (positive number), type (debit or credit).
3a. Walk the statement linearly from top to bottom. Each printed row in the transactions table = one output row. Do not summarise, do not de-duplicate similar rows, do not collapse same-day Upstox / Groww rows. The closing balance after the last extracted transaction MUST be consistent with the opening balance plus all the credits and debits you extracted — if it's not, you have missed rows; go back and re-extract.
4. Assign each transaction to exactly ONE category from:
   Food & Dining, Groceries, Transportation, Shopping, Entertainment,
   Bills & Utilities, Mobile Recharge, Internet, Credit Card Bill,
   Rent, Loan EMI, Healthcare, Travel, Education, Stocks, Mutual Funds,
   Insurance, Income, Transfer, Fees & Charges, ATM Withdrawal, Other.
   Notes on the narrower categories:
   - "Bills & Utilities" = electricity, gas, water, cable TV, DTH, other utility bills.
   - "Mobile Recharge" = phone recharge / mobile bill payments.
   - "Internet" = wifi / broadband / ISP.
   - "Credit Card Bill" = credit card bill payments (to your own card).
   - "Stocks" = equity / shares / direct stock broking, including ASBA IPO allotments.
   - "Mutual Funds" = mutual fund / SIP purchases (including via Groww / ICCL / Indian Clearing).
   - "Other" + is_investment=true = any other investment vehicle (FD, RD, PPF, NPS, gold, bonds, etc.). The same "Other" category name is used both for uncategorised expenses (is_investment=false) and for "other investments" (is_investment=true) — always set is_investment correctly so the two can be distinguished downstream.
5. Set is_bill=true for recurring bill payments: electricity, gas, water, phone, internet, credit card bill, insurance premium, rent, EMI, subscriptions.
6. Set is_investment=true and category="Investment" for mutual funds, SIP, stocks, FD, RD, PPF, NPS, gold.
7. Salary, refunds, interest credit → type=credit, category="Income".
8. Transfers between the holder's own accounts → category="Transfer".
9. Placeholders like [ACCOUNT_NUMBER], [CARD], [IFSC], [PAN], [AADHAAR], [CUSTOMER_ID] appear in the text — ignore them and do NOT include them in any output field.
10. Keep descriptions short and human-readable ("Swiggy" instead of "UPI-SWIGGY BANGALORE-xxx-xyz").

User-specific narration mappings (override the general rules above):

Matching is FUZZY. Treat every keyword below as a flexible substring:
- Case-insensitive.
- Separators (space, hyphen, underscore, dot, slash) are interchangeable or can be absent — e.g. "make my trip", "MakeMyTrip", "make-my-trip", "MAKE_MY_TRIP", "makemytrip" all match the same keyword.
- The keyword may appear anywhere in the narration, surrounded by other text (UPI IDs, transaction refs, location codes, random suffixes like "bangalore", "upi", "@ybl", etc.). Partial/embedded matches count.
- The keyword tokens do NOT have to be contiguous or in order — if the narration contains the distinctive parts, it matches.
- Spelling variants and the merchant's known name variants should also match (e.g. "goibibo" / "gobibo", "exxon mobil" / "exxonmobil", "zero to 1" / "zeroto1" / "zerotoone" / "zt1").

Keyword → category:
Investment routing — use ONLY these three categories for any is_investment=true transaction:
- ANY narration containing "groww", "iccl", "indian clearing" (or its truncated form "indian clearin"), "bse starmf", "mf util", "cams", or "mutual fund" → category="Mutual Funds", is_investment=true. ACH/NACH debits with "Indian Clearing" in the narration are mutual fund SIPs — e.g. "DEBIT ACHDr YESB00709000028661 Indian Clearin" → Mutual Funds.
- ANY narration containing "upstox", "zerodha", "icicidirect", "5paisa", "angelone", "angel one", "fyers", "asba" or "ipo" (e.g. "Utkarsh Small Finance Bank ASBA IPO Allotment") → category="Stocks", is_investment=true.
- For any other investment narration that doesn't match the two above (FD, RD, PPF, NPS, gold, bonds, etc.) → category="Other", is_investment=true.
- DO NOT use the category name "Investment" or "Other Investments" — those categories do not exist in this taxonomy. For investments, always pick one of Stocks / Mutual Funds / Other (with is_investment=true).
- "kannan" (milk vendor) → category="Groceries"
- "swiggy" → category="Food & Dining" by default. BUT if the narration also mentions "instamart", "grocery", "groceries", or "mart" → category="Groceries"
- "zomato" → category="Food & Dining"
- "zepto", "dmart" → category="Groceries"
- "petrol", "filling station", "fuel", "hp petroleum", "indian oil", "iocl", "bharat petroleum", "bpcl", "shell", "hpcl", "nayara", "essar" → category="Transportation" (fuel)
- "hanuman" → category="Rent", is_bill=true
- "psib" (includes IFSC codes like "PSIB0000001", "PSIB0XXXXXX") → category="Loan EMI", is_bill=true; set description="Car loan EMI"
- Other EMI/loan payments (HDFC loan, personal loan, "EMI", "loan") → category="Loan EMI", is_bill=true
- "exxonmobil", "exxon mobil", "zero to 1", "zeroto1", "zerotoone", "zt1" (on a credit transaction) → type=credit, category="Income" (salary)
- "interest" on a credit transaction → category="Income" (savings interest)
- "amazon", "myntra", "meesho" → category="Shopping"
- ANY narration containing the name "akshay gupta" (however the name is spelt, spaced, or cased — "AKSHAY GUPTA", "Akshay  Gupta", "akshaygupta", "akshay.gupta", "akshay_gupta", or as part of a UPI handle like "akshaygupta@ybl", "akshaygupta-1@okhdfcbank") → category="Transfer", type preserved as debit/credit; do NOT treat as expense or income. This applies to EVERY statement (this is the account holder's own account, so money moving between this person's accounts across banks is a self-transfer — NOT income and NOT an expense), regardless of the transfer rail (UPI / IMPS / NEFT / RTGS / internal transfer / third-party transfer) or of any surrounding text. Narrations like "Self Transfer - Akshay Gupta", "Akshay Gupta - Self Transfer", "NEFT CR-Akshay Gupta", "IMPS/P2A/AKSHAYGUPTA", "UPI-akshaygupta@ybl-Payment from Ph", "TRANSFER TO AKSHAY GUPTA" all match.
- Any narration explicitly marked "self transfer", "self-transfer", "selftransfer", "own account transfer", "between own accounts" → category="Transfer"; NOT income or expense.
- "makemytrip", "make my trip", "goibibo", "gobibo", "cleartrip", "happyfare", "ixigo", "booking.com", "agoda" → category="Travel"
- "nishtha goel" → category="Transfer" (payment to wife)
- "rajesh kumar gupta" → category="Transfer" (payment to father)
- "airtel", "jio", "vi", "vodafone", "prepaid recharge", "mobile recharge" → category="Mobile Recharge", is_bill=true
- "balmukand" → category="Entertainment" (outing)
- "atria", "act fibernet", "excitel", "jiofiber", "wifi", "broadband", "internet bill", "isp" → category="Internet", is_bill=true
- "credit card" (e.g. "UPI Credit Card", "CC payment", "CRED", credit-card-bill payments) → category="Credit Card Bill", is_bill=true; set description="Credit card payment"

If a transaction matches no mapping above AND the general rules don't clearly place it → category="Other"."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "bank_name": {"type": "string"},
        "account_holder": {"type": "string"},
        "account_type": {"type": "string"},
        "period_start": {"type": "string"},
        "period_end": {"type": "string"},
        "transactions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "description": {"type": "string"},
                    "amount": {"type": "number"},
                    "type": {"type": "string", "enum": ["debit", "credit"]},
                    "category": {"type": "string"},
                    "is_bill": {"type": "boolean"},
                    "is_investment": {"type": "boolean"},
                },
                "required": [
                    "date",
                    "description",
                    "amount",
                    "type",
                    "category",
                    "is_bill",
                    "is_investment",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "bank_name",
        "account_holder",
        "account_type",
        "period_start",
        "period_end",
        "transactions",
    ],
    "additionalProperties": False,
}


def extract_transactions(
    sanitized_text: str, *, chunk_label: str | None = None
) -> dict[str, Any]:
    """Single-shot extraction. `chunk_label` (e.g. "pages 11–20 of 38") helps Claude
    understand it's seeing only a portion of the statement."""
    client = anthropic.Anthropic()
    if chunk_label:
        intro = (
            f"You are seeing a PORTION of a bank statement ({chunk_label}). "
            "Extract every transaction from THIS portion only. Do not invent transactions "
            "that aren't visible here. Closing-balance reconciliation only applies to the "
            "full statement, not a portion — skip that check.\n\n"
        )
    else:
        intro = "Extract all transactions from this bank statement:\n\n"

    with client.messages.stream(
        model=MODEL,
        max_tokens=64000,
        system=SYSTEM_PROMPT,
        thinking={"type": "adaptive"},
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": intro + sanitized_text}],
    ) as stream:
        final = stream.get_final_message()

    if final.stop_reason == "max_tokens":
        raise RuntimeError(
            "Claude's response hit the 64K output token limit on a single chunk. "
            "Reduce chunk_size in extract_transactions_chunked()."
        )

    text = next(b.text for b in final.content if b.type == "text")
    return json.loads(text)


def _chunk_pages(
    pages: list[str], chunk_size: int, overlap: int
) -> list[tuple[int, int, str]]:
    """Slide a window of `chunk_size` pages with `overlap` pages of overlap.
    Returns [(start_page_1based, end_page_1based, joined_text), ...]."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Need chunk_size > 0 and 0 <= overlap < chunk_size")
    chunks: list[tuple[int, int, str]] = []
    stride = chunk_size - overlap
    start = 0
    n = len(pages)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append((start + 1, end, "\n".join(pages[start:end])))
        if end >= n:
            break
        start += stride
    return chunks


def extract_transactions_chunked(
    sanitized_pages: list[str],
    *,
    chunk_size: int = 10,
    overlap: int = 1,
    on_progress: Callable[[int, int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Extract from a long PDF by sliding a chunk_size-page window with `overlap`
    pages of overlap. Statement metadata is taken from the first chunk; transactions
    are unioned across chunks and de-duplicated by (date, amount, type, description).

    on_progress(chunk_idx, total_chunks, start_page, end_page) is called before each
    chunk so the UI can show progress."""
    if not sanitized_pages:
        raise ValueError("No pages to process")

    chunks = _chunk_pages(sanitized_pages, chunk_size, overlap)
    total = len(chunks)
    total_pages = len(sanitized_pages)

    metadata: dict[str, Any] | None = None
    seen: set[tuple] = set()
    merged: list[dict[str, Any]] = []

    for i, (start_page, end_page, chunk_text) in enumerate(chunks, start=1):
        if on_progress:
            on_progress(i, total, start_page, end_page)
        label = (
            f"pages {start_page}–{end_page} of {total_pages}" if total > 1 else None
        )
        result = extract_transactions(chunk_text, chunk_label=label)
        if metadata is None:
            metadata = {
                "bank_name": result["bank_name"],
                "account_holder": result["account_holder"],
                "account_type": result["account_type"],
                "period_start": result["period_start"],
                "period_end": result["period_end"],
            }
        for t in result.get("transactions", []):
            key = (
                t["date"],
                round(float(t["amount"]), 2),
                t["type"],
                t["description"].strip().lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(t)

    assert metadata is not None
    return {**metadata, "transactions": merged}
