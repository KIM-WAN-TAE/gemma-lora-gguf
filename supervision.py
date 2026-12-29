"""Completion-only labels for tokenized chat examples."""


def completion_labels(full_ids, prompt_ids):
    if not prompt_ids or full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Prompt tokens must be a non-empty prefix of the conversation")
    return [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]


def has_target(example):
    return any(label != -100 for label in example["labels"])
