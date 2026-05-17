#!/usr/bin/env python3
import argparse
import json
import re

import pandas as pd
from openai import APITimeoutError, BadRequestError, OpenAI
from tqdm import tqdm

CHUNK_PROMPT = """\
You are analyzing social media posts from StockTwits, a financial trading platform.
Below is a batch of posts about a stock. Respond ONLY with a JSON object — no markdown, no explanation.

Posts:
{text}

JSON keys required:
- "sentiment": one of "bullish", "bearish", "mixed", "neutral"
- "summary": 5-6 sentence plain-English summary of what people are saying
- "themes": list of key topics or themes discussed (e.g. ["earnings", "Fed rate", "short squeeze"])
- "notable_mentions": list of specific tickers, events, or price targets mentioned\
"""

SYNTHESIS_PROMPT = """\
You are consolidating multiple partial analyses of financial social media posts into one final report.
Respond ONLY with a JSON object — no markdown, no explanation.

Partial analyses:
{summaries}

JSON keys required:
- "sentiment": one of "bullish", "bearish", "mixed", "neutral"
- "summary": 2-3 sentence consolidated summary of the overall narrative
- "themes": combined and deduplicated list of key topics
- "notable_mentions": combined and deduplicated list of tickers, events, or price targets\
"""

# Static overhead: length of prompt template minus the placeholder itself
_CHUNK_OVERHEAD_CHARS = len(CHUNK_PROMPT) - len("{text}")
_SYNTH_OVERHEAD_CHARS = len(SYNTHESIS_PROMPT) - len("{summaries}")


def _trim_prompt_content(prompt: str, max_chars: int) -> str:
    """Trim the variable content block of a prompt to fit within max_chars.

    Preserves the header and footer (JSON instruction) of CHUNK_PROMPT /
    SYNTHESIS_PROMPT so the model still knows what to output.
    """
    if len(prompt) <= max_chars:
        return prompt
    for sep in ("Posts:\n", "Partial analyses:\n"):
        idx = prompt.find(sep)
        if idx == -1:
            continue
        header  = prompt[:idx + len(sep)]
        rest    = prompt[idx + len(sep):]
        foot_idx = rest.rfind("\n\nJSON keys required:")
        if foot_idx == -1:
            footer, content = "", rest
        else:
            footer, content = rest[foot_idx:], rest[:foot_idx]
        budget = max_chars - len(header) - len(footer)
        if budget > 50:
            content = content[:budget]
            # trim to last word boundary
            if " " in content:
                content = content[:content.rfind(" ")]
            return header + content + footer
    # Fallback: hard-truncate at word boundary
    trimmed = prompt[:max_chars]
    return trimmed[:trimmed.rfind(" ")] if " " in trimmed else trimmed


class SentimentAnalyzer:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:1234/v1",
        model: str = "local-model",
        context_tokens: int = 4096,
        chars_per_token: float = 2.5,
        response_reserve_tokens: int = 600,
        timeout: float | None = 120,
    ):
        self.client = OpenAI(base_url=base_url, api_key="lm-studio", timeout=timeout)
        self.model = model
        self._context_tokens = context_tokens
        self._response_reserve_tokens = response_reserve_tokens
        self.chars_per_token = chars_per_token
        self._recompute_chunk_sizes()

    def _recompute_chunk_sizes(self):
        budget = int((self._context_tokens - self._response_reserve_tokens) * self.chars_per_token)
        self.chunk_size_chars = max(256, budget - _CHUNK_OVERHEAD_CHARS)
        self.synth_size_chars = max(256, budget - _SYNTH_OVERHEAD_CHARS)

    def _call_llm(self, prompt: str) -> str:
        for attempt in range(2):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                    max_tokens=self._response_reserve_tokens,
                )
                break
            except BadRequestError as e:
                if attempt > 0:
                    raise
                m = re.search(r'n_keep:\s*(\d+).*?n_ctx:\s*(\d+)', str(e))
                if not m:
                    raise
                n_keep, n_ctx = int(m.group(1)), int(m.group(2))
                # Derive exact chars/token from the error and shrink all future chunks
                self.chars_per_token = (len(prompt) / n_keep) * 0.85
                self._recompute_chunk_sizes()
                safe_chars = int(
                    (n_ctx - self._response_reserve_tokens) * self.chars_per_token
                )
                prompt = _trim_prompt_content(prompt, safe_chars)
            except APITimeoutError:
                if attempt > 0:
                    raise
                # Trim the prompt by half and shrink future chunk sizes to match
                new_chars = len(prompt) // 2
                prompt = _trim_prompt_content(prompt, new_chars)
                self.chars_per_token *= 0.6
                self._recompute_chunk_sizes()

        # Refine calibration from actual token usage on success
        if response.usage and response.usage.prompt_tokens:
            actual = len(prompt) / response.usage.prompt_tokens
            self.chars_per_token = 0.8 * self.chars_per_token + 0.2 * actual
            self._recompute_chunk_sizes()
        if not response.choices:
            raise RuntimeError(
                f"LM Studio returned no choices. "
                f"Finish reason: {getattr(response, 'finish_reason', 'unknown')}. "
                "Make sure a model is loaded and fully initialised in LM Studio."
            )
        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError(
                "LM Studio returned a choice with null content. "
                "The model may still be loading — wait a moment and retry."
            )
        return content.strip()

    def _parse_response(self, raw: str) -> dict:
        raw = raw.strip()
        # Strip markdown code fences
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw

        def _try_loads(text: str):
            # Normalise curly/smart quotes that some models emit
            text = text.replace('“', '"').replace('”', '"')
            text = text.replace('‘', "'").replace('’', "'")
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
            # Python-style dicts (True/False/None, single quotes)
            try:
                import ast
                # ast.literal_eval calls ast.parse('<unknown>') internally;
                # invalid escape sequences in LLM output (e.g. \_) produce
                # SyntaxWarning — strip them before parsing.
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    result = ast.literal_eval(text)
                if isinstance(result, dict):
                    return result
            except (ValueError, SyntaxError):
                pass
            return None

        # 1. Direct parse
        result = _try_loads(raw)
        if result:
            return result

        # 2. Extract JSON object from surrounding prose
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            result = _try_loads(match.group())
            if result:
                return result

        # 3. Field-level regex fallback — at least get sentiment and summary
        def _extract(pattern):
            m = re.search(pattern, raw, re.DOTALL | re.IGNORECASE)
            return m.group(1).strip() if m else None

        sentiment = _extract(r'"sentiment"\s*:\s*"([^"]+)"')
        summary = _extract(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)"')
        return {
            "sentiment": sentiment,
            "summary": summary,
            "themes": [],
            "notable_mentions": [],
        }

    def _split_into_chunks(self, text: str, max_chars: int) -> list[str]:
        words = text.split()
        chunks, current_words, current_chars = [], [], 0
        for word in words:
            word_chars = len(word) + 1
            if current_chars + word_chars > max_chars and current_words:
                chunks.append(" ".join(current_words))
                current_words, current_chars = [word], word_chars
            else:
                current_words.append(word)
                current_chars += word_chars
        if current_words:
            chunks.append(" ".join(current_words))
        return chunks

    def _synthesize(self, summaries: list[str], depth: int = 0) -> dict:
        """Recursively synthesize a list of JSON summary strings into one result."""
        if depth > 10:
            # Safety valve: just concatenate everything and do a best-effort parse
            return {"sentiment": "mixed", "summary": "Too many levels of summarization.",
                    "themes": [], "notable_mentions": []}

        summaries_block = "\n\n---\n\n".join(summaries)
        if len(summaries_block) <= self.synth_size_chars:
            raw = self._call_llm(SYNTHESIS_PROMPT.format(summaries=summaries_block))
            return self._parse_response(raw)

        # Summaries block is too large: batch into groups that fit, then recurse
        batches = self._split_into_chunks(summaries_block, self.synth_size_chars)
        intermediate = []
        for batch in tqdm(batches, desc=f"  synth-L{depth+1}", leave=False):
            raw = self._call_llm(SYNTHESIS_PROMPT.format(summaries=batch))
            intermediate.append(json.dumps(self._parse_response(raw)))
        return self._synthesize(intermediate, depth=depth + 1)

    def analyze_text(self, text: str) -> dict:
        if not text or not text.strip():
            return {"sentiment": None, "summary": None, "themes": [], "notable_mentions": []}

        if len(text) <= self.chunk_size_chars:
            return self._parse_response(self._call_llm(CHUNK_PROMPT.format(text=text)))

        chunks = self._split_into_chunks(text, self.chunk_size_chars)
        partial_summaries = []
        for chunk in tqdm(chunks, desc="  chunks", leave=False):
            result = self._parse_response(self._call_llm(CHUNK_PROMPT.format(text=chunk)))
            partial_summaries.append(json.dumps(result))

        return self._synthesize(partial_summaries)

    def analyze_dataframe(self, df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
        records = []
        pbar = tqdm(df.iterrows(), total=len(df), desc="Analyzing days")
        for date, row in pbar:
            date_str = str(date)[:10]
            pbar.set_description(f"Analyzing {date_str}")
            analysis = self.analyze_text(str(row[text_col]))
            sentiment = analysis.get("sentiment") or "n/a"
            summary = analysis.get("summary") or ""
            tqdm.write(f"  {date_str}  [{sentiment}]  {summary}")
            records.append({
                "date": date,
                "llm_sentiment": sentiment if sentiment != "n/a" else None,
                "llm_summary": analysis.get("summary"),
                "llm_themes": analysis.get("themes"),
                "llm_notable_mentions": analysis.get("notable_mentions"),
            })
        return pd.DataFrame(records).set_index("date")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze daily StockTwits text with a local LLM via LM Studio"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to preprocessed CSV (output of preprocessing.py)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output CSV path (default: replaces .csv with _llm.csv)")
    parser.add_argument("--base-url", type=str, default="http://localhost:1234/v1",
                        help="LM Studio API base URL (default: http://localhost:1234/v1)")
    parser.add_argument("--model", type=str, default="local-model",
                        help="Model name as shown in LM Studio (default: local-model)")
    parser.add_argument("--context-tokens", type=int, default=4096,
                        help="Model context window in tokens (default: 4096)")
    parser.add_argument("--chars-per-token", type=float, default=2.5,
                        help="Estimated chars per token for chunking (default: 2.5; "
                             "lower = more conservative, fewer tokens per chunk)")
    parser.add_argument("--text-col", type=str, default="text",
                        help="Name of the text column in the input CSV (default: text)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Request timeout in seconds (default: none — local models can be slow)")
    args = parser.parse_args()

    df = pd.read_csv(args.input, index_col=0, parse_dates=True)

    analyzer = SentimentAnalyzer(
        base_url=args.base_url,
        model=args.model,
        context_tokens=args.context_tokens,
        chars_per_token=args.chars_per_token,
        timeout=args.timeout,
    )
    results = analyzer.analyze_dataframe(df, text_col=args.text_col)

    output_path = args.output or args.input.replace(".csv", "_llm.csv")
    results.to_csv(output_path)
    print(f"Saved {len(results)} rows to {output_path}")
