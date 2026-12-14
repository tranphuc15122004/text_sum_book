def batch_segments(segments: list[str], max_tokens=2000) -> list[list[str]]:
    batches = []
    current_batch = []
    current_tokens = 0

    for seg in segments:
        n_tokens = len(seg.split()) # Ước lượng
        if n_tokens > max_tokens:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            batches.append([seg])
            continue

        if current_tokens + n_tokens > max_tokens:
            batches.append(current_batch)
            current_batch = [seg]
            current_tokens = n_tokens
        else:
            current_batch.append(seg)
            current_tokens += n_tokens

    if current_batch:
        batches.append(current_batch)

    return batches
