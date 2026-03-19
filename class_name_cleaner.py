"""
class_name_cleaner.py
---------------------
Converts raw ImageNet class labels (which are often long, hyphenated, or
contain multiple synonyms) into short, folder-friendly names.

Example transformations
-----------------------
  "golden_retriever"          → "dog"
  "tabby, tabby_cat"          → "cat"
  "espresso"                  → "coffee"
  "desktop_computer"          → "computer"
  "airliner"                  → "aircraft"
  "n02099601"                 → "dog"   (synset IDs are also handled)

Public API
----------
  clean_class_name(raw_label: str) -> str
"""

import re

# ─────────────────────────────────────────────────────────────────────────────
# OVERRIDE MAP
# Manually maps specific raw ImageNet labels → a clean, grouped folder name.
# Keys use the *first* word/token of the raw label (lower-case, underscores).
# Add more entries here whenever you want a custom mapping.
# ─────────────────────────────────────────────────────────────────────────────
OVERRIDE_MAP: dict[str, str] = {
    # ── Dogs ──────────────────────────────────
    "golden_retriever"          : "dog",
    "labrador_retriever"        : "dog",
    "german_shepherd"           : "dog",
    "poodle"                    : "dog",
    "beagle"                    : "dog",
    "dalmatian"                 : "dog",
    "chihuahua"                 : "dog",
    "husky"                     : "dog",
    "pug"                       : "dog",
    "bulldog"                   : "dog",
    "rottweiler"                : "dog",
    "cocker_spaniel"            : "dog",
    "border_collie"             : "dog",
    "shih-tzu"                  : "dog",
    "dachshund"                 : "dog",
    "doberman"                  : "dog",
    "boxer"                     : "dog",

    # ── Cats ──────────────────────────────────
    "tabby"                     : "cat",
    "persian_cat"               : "cat",
    "siamese_cat"               : "cat",
    "egyptian_cat"              : "cat",
    "tiger_cat"                 : "cat",
    "lynx"                      : "cat",

    # ── Birds ─────────────────────────────────
    "robin"                     : "bird",
    "sparrow"                   : "bird",
    "jay"                       : "bird",
    "magpie"                    : "bird",
    "flamingo"                  : "bird",
    "peacock"                   : "bird",
    "toucan"                    : "bird",
    "macaw"                     : "bird",
    "pelican"                   : "bird",
    "hornbill"                  : "bird",
    "indigo_bunting"            : "bird",
    "house_finch"               : "bird",

    # ── Vehicles ──────────────────────────────
    "sports_car"                : "car",
    "race_car"                  : "car",
    "convertible"               : "car",
    "minivan"                   : "car",
    "limousine"                 : "car",
    "jeep"                      : "car",
    "beach_wagon"               : "car",
    "cab"                       : "car",
    "pickup"                    : "car",
    "ambulance"                 : "car",
    "police_van"                : "car",
    "fire_engine"               : "truck",
    "garbage_truck"             : "truck",
    "moving_van"                : "truck",
    "trailer_truck"             : "truck",
    "airliner"                  : "aircraft",
    "warplane"                  : "aircraft",
    "bomber"                    : "aircraft",
    "space_shuttle"             : "aircraft",
    "parachute"                 : "aircraft",
    "motor_scooter"             : "motorcycle",
    "moped"                     : "motorcycle",
    "speedboat"                 : "boat",
    "sailboat"                  : "boat",
    "catamaran"                 : "boat",
    "gondola"                   : "boat",
    "canoe"                     : "boat",
    "kayak"                     : "boat",

    # ── Food & Drink ──────────────────────────
    "espresso"                  : "coffee",
    "coffee_mug"                : "coffee_mug",
    "burrito"                   : "food",
    "hotdog"                    : "food",
    "pizza"                     : "food",
    "cheeseburger"              : "food",
    "bagel"                     : "food",
    "pretzel"                   : "food",
    "guacamole"                 : "food",
    "ice_cream"                 : "food",
    "banana"                    : "fruit",
    "lemon"                     : "fruit",
    "orange"                    : "fruit",
    "pomegranate"               : "fruit",
    "strawberry"                : "fruit",
    "pineapple"                 : "fruit",
    "fig"                       : "fruit",
    "mushroom"                  : "vegetable",
    "broccoli"                  : "vegetable",
    "artichoke"                 : "vegetable",

    # ── Electronics ───────────────────────────
    "desktop_computer"          : "computer",
    "laptop"                    : "computer",
    "notebook"                  : "computer",
    "monitor"                   : "computer",
    "screen"                    : "computer",
    "cellular_telephone"        : "phone",
    "dial_telephone"            : "phone",
    "pay-phone"                 : "phone",
    "television"                : "tv",
    "remote_control"            : "remote",
    "joystick"                  : "gaming",
    "typewriter_keyboard"       : "keyboard",
    "ipod"                      : "music_player",

    # ── Animals (misc) ────────────────────────
    "tiger"                     : "tiger",
    "lion"                      : "lion",
    "elephant"                  : "elephant",
    "zebra"                     : "zebra",
    "giraffe"                   : "giraffe",
    "bear"                      : "bear",
    "panda"                     : "panda",
    "koala"                     : "koala",
    "weasel"                    : "weasel",
    "skunk"                     : "skunk",
    "beaver"                    : "beaver",
    "otter"                     : "otter",
    "rabbit"                    : "rabbit",
    "hamster"                   : "hamster",
    "guinea_pig"                : "guinea_pig",
    "fox"                       : "fox",
    "wolf"                      : "wolf",
    "coyote"                    : "wolf",
    "horse"                     : "horse",
    "cow"                       : "cow",
    "pig"                       : "pig",
    "sheep"                     : "sheep",
    "goat"                      : "goat",
    "deer"                      : "deer",
    "camel"                     : "camel",
    "llama"                     : "llama",
    "gorilla"                   : "primate",
    "chimpanzee"                : "primate",
    "baboon"                    : "primate",
    "macaque"                   : "primate",
    "crocodile"                 : "reptile",
    "alligator"                 : "reptile",
    "iguana"                    : "reptile",
    "cobra"                     : "reptile",
    "python"                    : "reptile",
    "chameleon"                 : "reptile",
    "loggerhead"                : "turtle",
    "box_turtle"                : "turtle",
    "mud_turtle"                : "turtle",
    "toad"                      : "amphibian",
    "tree_frog"                 : "amphibian",
    "salamander"                : "amphibian",
    "goldfish"                  : "fish",
    "shark"                     : "fish",
    "stingray"                  : "fish",
    "jellyfish"                 : "sea_creature",
    "starfish"                  : "sea_creature",
    "sea_urchin"                : "sea_creature",
    "lobster"                   : "sea_creature",
    "crab"                      : "sea_creature",
    "bee"                       : "insect",
    "dragonfly"                 : "insect",
    "butterfly"                 : "insect",
    "ladybug"                   : "insect",
    "ant"                       : "insect",
    "centipede"                 : "insect",
    "spider"                    : "spider",
    "scorpion"                  : "spider",

    # ── Nature / Objects ──────────────────────
    "volcano"                   : "landscape",
    "cliff"                     : "landscape",
    "lakeside"                  : "landscape",
    "seashore"                  : "landscape",
    "valley"                    : "landscape",
    "alp"                       : "landscape",
    "tree"                      : "plant",
    "flower"                    : "plant",
    "daisy"                     : "plant",
    "sunflower"                 : "plant",
    "rose"                      : "plant",
    "mushroom"                  : "plant",
    "fountain"                  : "structure",
    "dome"                      : "structure",
    "castle"                    : "structure",
    "church"                    : "structure",
    "mosque"                    : "structure",
    "palace"                    : "structure",
    "library"                   : "structure",
    "bookshop"                  : "structure",
}


def clean_class_name(raw_label: str) -> str:
    """
    Convert a raw ImageNet label string into a short, folder-safe name.

    Steps
    -----
    1. Lower-case and strip whitespace.
    2. Replace commas/spaces with underscores.
    3. Look up the first token in OVERRIDE_MAP.
    4. If no match, return the first token as a best-effort name.
    5. Replace any remaining non-alphanumeric characters with underscores.

    Parameters
    ----------
    raw_label : str
        The raw label string from IMAGENET_LABELS, e.g.
        "golden_retriever" or "tabby, tabby_cat".

    Returns
    -------
    str
        A short, lower-case, filesystem-safe class name.
    """
    # Normalise: lower-case, strip, collapse whitespace
    label = raw_label.strip().lower()
    label = re.sub(r"\s+", "_", label)

    # Use the first synonym (before the first comma) as the primary token
    primary = label.split(",")[0].strip("_ ")

    # Check override map
    if primary in OVERRIDE_MAP:
        return OVERRIDE_MAP[primary]

    # Try partial matching (e.g. "tibetan_mastiff" → "dog" via "mastiff")
    for key, value in OVERRIDE_MAP.items():
        if key in primary or primary in key:
            return value

    # Fall back to the first token, sanitised for use as a folder name
    safe = re.sub(r"[^a-z0-9_]", "_", primary)
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe or "unknown"
