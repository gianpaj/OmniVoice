"""Write the request set for the engineering smoke corpus.

The corpus is ordinary speech plus documented human non-verbal tags, generated
by the unmodified base model. It exists to exercise the training loop
(backward pass, memory, checkpoints, resume, adapter loading). It is not an
animal candidate and carries no quality claim.
"""
import json
import sys

PLAIN = [
    "The kettle is on, and the windows are open to the morning air.",
    "She folded the map twice and slid it under the lamp.",
    "We can take the early train if the rain holds off.",
    "There is fresh bread on the counter and soup on the stove.",
    "He counted the steps from the gate to the old well.",
    "The garden needs water before the sun gets too high.",
    "Please leave the blue folder on the desk by the door.",
    "They walked along the river until the bridge came into view.",
    "I found your scarf behind the chair in the hallway.",
    "The lights in the harbor come on just after seven.",
    "Bring a warm coat, because the hills get cold at night.",
    "Her brother fixed the clock and wound it every Sunday.",
    "The bakery on the corner sells out before noon.",
    "Nobody noticed the small boat drifting past the pier.",
    "We painted the fence green and the shutters white.",
    "A soft wind moved the curtains in the quiet room.",
]
TAGGED = [
    "[laughter] I cannot believe you kept that old hat.",
    "You wore two different shoes to work. [laughter] Nobody said a word.",
    "[laughter] That is the third time the cat has stolen my seat.",
    "He tried to whistle and sneezed instead. [laughter] It was perfect.",
    "[sigh] The printer is out of paper again.",
    "I thought the meeting was tomorrow. [sigh] I will get my notes.",
    "[sigh] We have missed the last bus home.",
    "The cake fell on the floor. [sigh] At least the tea is hot.",
    "[laughter] You packed a kite for a business trip.",
    "The dog hid my keys in the laundry. [laughter] He looked so proud.",
    "[sigh] It has rained every day this week.",
    "The lift is broken. [sigh] It is nine floors up.",
]
DEV = [
    "The market opens early, so we should leave before breakfast.",
    "Put the letters in the top drawer and lock it.",
    "[laughter] You named the goldfish after your dentist.",
    "The tickets are for Friday. [sigh] Today is Saturday.",
]


def rows(prefix, texts, seeds):
    for seed in seeds:
        for i, text in enumerate(texts):
            yield {"id": f"{prefix}-{i:02d}-s{seed}", "text": text, "language": "en", "seed": seed}


def main(train_path, dev_path):
    with open(train_path, "x") as f:
        for r in rows("smoke-train", PLAIN + TAGGED, (11, 12)):
            f.write(json.dumps(r) + "\n")
    with open(dev_path, "x") as f:
        for r in rows("smoke-dev", DEV, (21, 22)):
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
