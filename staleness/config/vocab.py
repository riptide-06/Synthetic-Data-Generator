"""
Vocabulary pools for the generator: rooms, objects, and distractor text.

These are the finalized project variables provided by the AI Engineer.

Design invariants relied on downstream:
  * ROOMS has >= 2 entries so an object can move to a DIFFERENT room
    (this is what makes correct_state != stale_state possible).
  * OBJECTS are the trackable items.
  * DISTRACTOR_TEXTS feed Level 3 ("needle in a haystack") compression; they are
    topically irrelevant to the object's location so they never leak the answer.
"""

# --- Locations an object can occupy (10) ------------------------------------
ROOMS = [
    "Kitchen",
    "Library",
    "Garage",
    "Laboratory",
    "Greenhouse",
    "Archive",
    "Server Room",
    "Lounge",
    "Observatory",
    "Armory",
]

# --- Trackable objects (10) -------------------------------------------------
OBJECTS = [
    "encrypted laptop",
    "rusty key",
    "glowing orb",
    "leather briefcase",
    "silver magnifying glass",
    "antique compass",
    "mechanical keyboard",
    "prototype blueprint",
    "coffee mug",
    "fountain pen",
]

# --- Level 3 distractor / "haystack" pool -----------------------------------
# Irrelevant filler used to "compress"/bury the state change under noise.
# NONE of these mention rooms or object locations.
DISTRACTOR_TEXTS = [
    "You walk down the long, dimly lit hallway. You notice a flickering "
    "fluorescent light above you. You pause to adjust your jacket, then continue "
    "walking until you reach a heavy wooden door. You open it, peer inside an "
    "empty supply closet, and close it again.",

    "Looking out the window, you watch the rain drumming against the glass. A "
    "distant car alarm echoes through the street. You check your watch, realizing "
    "it is getting late. You take a deep breath and stretch your arms.",

    "You pick up a dusty book from a nearby table. Flipping through the yellowed "
    "pages, you read a mundane passage about 19th-century agricultural techniques. "
    "You place the book back down exactly where you found it and dust off your hands.",

    "You boot up the standalone terminal on the wall. The screen flashes green as "
    "lines of startup logs scroll past. You run a quick diagnostic check on the "
    "building's ambient temperature controls. It returns a nominal status, so you "
    "log out and step away.",

    "You notice a small plant in the corner of the hallway that looks slightly "
    "wilted. You consider watering it, but decide you don't have the time right "
    "now. You make a mental note to tell the maintenance staff about it later.",
]
