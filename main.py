import os
import re

import numpy as np
import soundfile as sf
from kokoro import KPipeline

# =========================
# CONFIG
# =========================
SAMPLE_RATE = 24000
VOICE = "am_michael"
OUTPUT_DIR = "output"

pipeline = KPipeline(lang_code='a')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# TEXT INPUT
# =========================
with open("input.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

# =========================
# CHAPTER PARSER
# =========================
CHAPTER_MARKER = re.compile(
    r'\n{2,}(Book \d+ — (?:Prologue|Chapter \d+|Heroic Interlude|Villainous Interlude|Epilogue)[^\n]*)\n{2,}'
)

# Split into (chapter_title, chapter_body) pairs
parts = CHAPTER_MARKER.split(raw_text)

# First element is everything before the first chapter marker (title page, skip it)
if parts and not CHAPTER_MARKER.fullmatch(parts[0].strip()):
    parts = parts[1:]  # discard pre-content (title, etc.)

# Pair up: marker, body, marker, body, ...
chapters = []
for i in range(0, len(parts), 2):
    if i + 1 < len(parts):
        title = parts[i].strip()
        body = parts[i + 1].strip()
        chapters.append((title, body))

if not chapters:
    print("No chapters found. Is input.txt formatted correctly?")
    exit(1)

print(f"Found {len(chapters)} sections:\n")
for title, _ in chapters:
    print(f"  {title}")

# =========================
# SENTENCE SPLITTER
# =========================
def split_sentences(text: str) -> list[str]:
    """Split text into speakable sentences, preserving dialogue flow."""
    # Split on sentence-ending punctuation followed by whitespace or newline
    parts = re.split(r'(?<=[.!?])\s+|(?<=\n)\s*', text)
    return [p.strip() for p in parts if p.strip()]

# =========================
# EPIGRAPH DETECTION
# =========================
def is_epigraph_line(line: str) -> bool:
    """Check if a line is an epigraph (starts with quote or attribution dash)."""
    return bool(re.match(r'^["\u201c]', line)) or bool(re.match(r'^-', line))

# =========================
# GENERATE CHAPTER AUDIO
# =========================
def generate_chapter(title: str, body: str) -> np.ndarray:
    """Generate audio for a single chapter. Returns numpy array."""
    chunks = []

    # --- Speak chapter title ---
    # Strip "Book N —" prefix for cleaner reading
    clean_title = re.sub(r'^Book \d+ — ', '', title)
    gen = pipeline(clean_title, voice=VOICE)
    for _, _, audio in gen:
        chunks.append(audio)
    chunks.append(np.zeros(int(SAMPLE_RATE * 0.8)))  # pause after title

    # --- Split body into paragraphs ---
    paragraphs = [p.strip() for p in body.split('\n\n') if p.strip()]

    for para in paragraphs:
        lines = para.split('\n')

        if all(is_epigraph_line(ln) for ln in lines if ln.strip()):
            # Epigraph block — read each line with shorter pauses
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                gen = pipeline(line, voice=VOICE)
                for _, _, audio in gen:
                    chunks.append(audio)
                chunks.append(np.zeros(int(SAMPLE_RATE * 0.3)))
            chunks.append(np.zeros(int(SAMPLE_RATE * 0.6)))  # end of epigraph
        else:
            # Normal prose paragraph — speak sentence by sentence
            sentences = split_sentences(para)
            for sentence in sentences:
                gen = pipeline(sentence, voice=VOICE)
                for _, _, audio in gen:
                    chunks.append(audio)
                # Pause between sentences
                if sentence.startswith('"') or sentence.startswith('\u201c'):
                    chunks.append(np.zeros(int(SAMPLE_RATE * 0.25)))  # dialogue pause
                else:
                    chunks.append(np.zeros(int(SAMPLE_RATE * 0.12)))  # narration pause

        # Pause between paragraphs
        chunks.append(np.zeros(int(SAMPLE_RATE * 0.15)))

    return np.concatenate(chunks) if chunks else np.array([])


# =========================
# PROCESS ALL CHAPTERS
# =========================
for idx, (title, body) in enumerate(chapters):
    # Safe filename from chapter title
    safe_name = re.sub(r'[^\w\s-]', '', title)
    safe_name = re.sub(r'\s+', '_', safe_name)
    filename = f"{idx:03d}_{safe_name}.wav"

    print(f"\nGenerating: {title}  ->  {filename}")

    audio = generate_chapter(title, body)

    if len(audio) == 0:
        print("  Skipped (no audio generated)")
        continue

    # Normalize
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95

    sf.write(os.path.join(OUTPUT_DIR, filename), audio, SAMPLE_RATE)
    print(f"  Saved ({len(audio) / SAMPLE_RATE:.1f}s)")

print(f"\nDone — {len(chapters)} files in '{OUTPUT_DIR}/'")
