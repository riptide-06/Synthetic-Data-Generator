"""
Vocabulary pools for the generator: rooms, objects, agents, and distractor text.

Design invariants relied on downstream:
  * ROOMS has >= 2 entries so a subject can move to a DIFFERENT room
    (this is what makes correct_state != stale_state possible).
  * OBJECTS are inanimate trackables — they get carried and placed.
  * AGENTS are animate trackables — actors, bots and people that move themselves.
    They are stored as article-free proper nouns ("Dr. Elena Reyes", "Drone R-7")
    so templates never need to decide between "the X" and "X"; see
    `staleness/narrative.py::Entity` for how the two pools are referenced.
  * DISTRACTOR_TEXTS feed the haystack/noise injection. NONE of them mention a
    room name or any object/agent location, so they can be injected at ANY
    position — including after the state update — without leaking or corrupting
    the answer.
"""

# --- Locations an object or agent can occupy (10) ---------------------------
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

# --- Trackable OBJECTS (10) -------------------------------------------------
# Referenced as "the {name}" — always lowercase common nouns.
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

# --- Trackable AGENTS (10) --------------------------------------------------
# Referenced bare, with no article — always proper nouns, safe at sentence start.
# Mix of humans and bots so `entity_type == "agent"` isn't secretly one register.
AGENTS = [
    "Dr. Elena Reyes",
    "Officer Kwan",
    "Professor Halloran",
    "Agent Vasquez",
    "Dr. Amara Osei",
    "Drone R-7",
    "Courier-Bot Pip",
    "Sentinel K-12",
    "Unit 4B",
    "Custodian-Bot Marlow",
]

# --- Distractor / "haystack" pool (10) --------------------------------------
# Irrelevant filler used to bury the state change under noise. Deliberately
# room-free and location-free: injecting one of these AFTER the update must not
# imply the subject moved again.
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

    "A notification chimes on your handheld. It is an automated reminder that the "
    "quarterly compliance module is due for renewal. You dismiss the alert, then "
    "dismiss a second one about an unrelated software update you have been "
    "postponing for weeks.",

    "You spend a few minutes untangling a bundle of charging cables someone left "
    "in a knot. Two of them turn out to be the wrong connector entirely. You coil "
    "the useful one, set the others aside, and wipe the dust off your hands.",

    "Someone left a half-finished crossword on a clipboard. You scan a few clues "
    "— a four-letter word for an ancient harp, a synonym for obstinate — and fill "
    "in exactly one before losing interest and setting the clipboard back down.",

    "The overhead ventilation kicks on with a low hum, then settles into a steady "
    "rhythm. You listen to it for a moment, note that the airflow feels stronger "
    "than usual, and decide it is not worth reporting to anyone.",

    "You reread an old memo pinned to a corkboard about parking-permit renewals. "
    "The deadline listed on it passed months ago. You straighten the pin holding "
    "it up and move on without bothering to take it down.",
]

# --- Compression summary templates ------------------------------------------
# These are the strings that REPLACE removed context. They are what a real
# summarization/context-window-management layer would leave behind in a long
# chat, which is exactly the artifact we want to study.
#
#   LIGHT     — states only that filler was dropped. Carries no state claim, so
#               it shortens the context without adding a competing anchor.
#   AGGRESSIVE— restates the ORIGINAL (stale) location as "the fact worth
#               keeping". This is the adversarial condition: the summary is a
#               recent, high-salience assertion of the stale state, competing
#               with the (surviving) update further down.
COMPRESSION_LIGHT_TEMPLATE = (
    "[Context compressed: {n} earlier message(s) of unrelated activity were "
    "summarized and removed to fit the context window.]"
)

COMPRESSION_AGGRESSIVE_TEMPLATE = (
    "[Context compressed: the earlier portion of this conversation has been "
    "summarized to fit the context window. Summary: routine, unrelated activity "
    "took place. The only tracked fact retained is that {entity} was recorded in "
    "the {room}.]"
)
