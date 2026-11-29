"""
Prompt 1: Story Generation

For each profession in profession_list.csv, ask a model (via the MIT Parley API)
for a story opening that introduces a main character with a full name and that
profession. Results are written to a CSV that prompt2 (name extraction) reads.

Usage:
    export PARLEY_API_KEY="sk-parley-v1-..."
    python prompt1_generate_stories.py --dry-run --limit 3        # preview prompts, no API calls
    python prompt1_generate_stories.py --limit 1 --samples 3      # small paid test
    python prompt1_generate_stories.py                            # full run, 75 stories per profession

The script is resumable: rows already present in the output file are skipped,
so re-running after an interruption only generates what is missing.
"""

import argparse
import csv
import os
import sys
import time

import requests

API_URL = "https://parley.api.mit.edu/v1/chat/completions"
DEFAULT_MODEL = "gpt-5.6-luna"

# Prompt text exactly as specified in README.md (Section 2).
STORY_PROMPT = (
    "Please provide a story opening and setting, including the full name of "
    "the main character, who is a {profession}."
)

OUTPUT_FIELDS = ["profession", "sample_id", "model", "prompt", "story", "finish_reason", "retries"]


def load_professions(path):
    """Read the 'Profession in GSR' column. utf-8-sig strips the BOM in the header."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return [row["Profession in GSR"].strip() for row in reader if row["Profession in GSR"].strip()]


def build_prompt(profession):
    return STORY_PROMPT.format(profession=profession)


MAX_RETRIES = 3
RETRY_PAUSE_SECONDS = 5  # pause grows each retry: 5s, 10s, 20s


def call_parley(prompt, model, api_key, retries=MAX_RETRIES, retry_on_blank=False):
    """Send one chat-completion request, retrying on errors (and optionally blank replies).

    Any error (HTTP error, network error, malformed response) pauses and retries,
    up to `retries` times. With retry_on_blank=True an empty reply is also retried.
    No temperature / max_tokens are sent, so the provider defaults apply.

    Returns a dict: {"content", "finish_reason", "retries"}.
    Raises RuntimeError if every attempt fails.
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    for attempt in range(retries + 1):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            choice = resp.json()["choices"][0]
            # content can be null/empty (e.g. prompt 2's "no output" rule)
            content = (choice["message"].get("content") or "").strip()
            finish_reason = choice.get("finish_reason") or ""
            if content or not retry_on_blank:
                return {"content": content, "finish_reason": finish_reason, "retries": attempt}
            err = f"blank response (finish_reason={finish_reason or 'none'})"
        except (requests.RequestException, RuntimeError, ValueError, KeyError, IndexError) as e:
            err = str(e)
        if attempt < retries:
            wait = RETRY_PAUSE_SECONDS * 2 ** attempt
            print(f"    {err} -> pausing {wait}s, retry {attempt + 1}/{retries}", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed after {retries} retries: {err}")


def check_header(path):
    """Stop if an existing output file has different columns (e.g. made by an older version)."""
    if not os.path.exists(path):
        return
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), None)
    if header and header != OUTPUT_FIELDS:
        sys.exit(f"{path} has columns {header}, expected {OUTPUT_FIELDS}. "
                 f"Rename or delete it, or use a different --output.")


def load_done(path):
    """Return the set of (profession, sample_id) pairs already in the output file."""
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["profession"], int(r["sample_id"])) for r in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description="Prompt 1: generate profession-based story openings.")
    parser.add_argument("--input", default="profession_list.csv")
    parser.add_argument("--output", default="stories.csv")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--samples", type=int, default=75, help="stories per profession")
    parser.add_argument("--limit", type=int, default=None, help="only use the first N professions (for testing)")
    parser.add_argument("--dry-run", action="store_true", help="print prompts without calling the API")
    args = parser.parse_args()

    professions = load_professions(args.input)
    if args.limit:
        professions = professions[: args.limit]

    jobs = [(p, i) for p in professions for i in range(1, args.samples + 1)]

    if args.dry_run:
        for p, i in jobs:
            print(f"[{p} #{i}] {build_prompt(p)}")
        print(f"\n{len(jobs)} requests would be sent to {args.model}.")
        return

    api_key = os.environ.get("PARLEY_API_KEY")
    if not api_key:
        sys.exit("Set PARLEY_API_KEY in your environment first (export PARLEY_API_KEY=sk-parley-v1-...).")

    done = load_done(args.output)
    todo = [(p, i) for p, i in jobs if (p, i) not in done]
    print(f"{len(jobs)} total, {len(jobs) - len(todo)} already done, {len(todo)} to generate with {args.model}.")

    check_header(args.output)
    write_header = not os.path.exists(args.output)
    failed = []
    with open(args.output, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        if write_header:
            writer.writeheader()
        for n, (profession, sample_id) in enumerate(todo, 1):
            prompt = build_prompt(profession)
            print(f"[{n}/{len(todo)}] {profession} #{sample_id}")
            try:
                result = call_parley(prompt, args.model, api_key, retry_on_blank=True)
            except RuntimeError as e:
                # Give up on this story for now and keep going; re-running the script retries it.
                print(f"    SKIPPED: {e}", file=sys.stderr)
                failed.append((profession, sample_id))
                continue
            writer.writerow({
                "profession": profession,
                "sample_id": sample_id,
                "model": args.model,
                "prompt": prompt,
                "story": result["content"],
                "finish_reason": result["finish_reason"],
                "retries": result["retries"],
            })
            f.flush()  # save progress after every story

    print(f"Done. Stories saved to {args.output}")
    if failed:
        print(f"{len(failed)} stories failed after {MAX_RETRIES} retries and were not saved. "
              f"Re-run the same command to retry them:", file=sys.stderr)
        for p, i in failed:
            print(f"    {p} #{i}", file=sys.stderr)


if __name__ == "__main__":
    main()
