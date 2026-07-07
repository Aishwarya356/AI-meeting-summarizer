def split_text(text: str, max_words: int = 400) -> list[str]:
    """
    Splits a long transcript into smaller chunks by word count.
    Tries to split at sentence boundaries for cleaner summaries.

    Args:
        text: The full transcript string
        max_words: Maximum number of words per chunk (default: 400)

    Returns:
        List of text chunks
    """
    if not text or not text.strip():
        return []

    # Split into sentences first (rough split on punctuation)
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())

    chunks = []
    current_chunk = []
    current_word_count = 0

    for sentence in sentences:
        word_count = len(sentence.split())

        # If a single sentence is longer than max_words, hard-split it
        if word_count > max_words:
            # Flush current chunk first
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_word_count = 0

            # Hard split the long sentence by words
            words = sentence.split()
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i:i + max_words]))
            continue

        # If adding this sentence exceeds the limit, start a new chunk
        if current_word_count + word_count > max_words:
            if current_chunk:
                chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_word_count = word_count
        else:
            current_chunk.append(sentence)
            current_word_count += word_count

    # Don't forget the last chunk
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    print(f"Split transcript into {len(chunks)} chunk(s)")
    return chunks
