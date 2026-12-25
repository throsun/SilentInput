COARSE = {
    "b": "B", "p": "B", "m": "B",
    "f": "F",
    "d": "D", "t": "D", "n": "D", "l": "D",
    "g": "G", "k": "G", "h": "G",
    "z": "S", "c": "S", "s": "S",
    "zh": "S", "ch": "S", "sh": "S", "r": "S",
    "j": "S", "q": "S", "x": "S",
    "y": "Y", "w": "Y", "": "Y",
}
FINER = {
    "b": "B", "p": "B", "m": "B", "f": "F",
    "d": "D", "t": "D", "n": "D", "l": "D",
    "g": "G", "k": "G", "h": "G",
    "z": "Z", "c": "Z", "s": "Z",
    "zh": "R", "ch": "R", "sh": "R", "r": "R",
    "j": "J", "q": "J", "x": "J",
    "y": "Y", "w": "Y", "": "Y",
}


def viseme(initial, table=COARSE):
    return table.get(initial, "Y")


def same_viseme(a, b, table=COARSE):
    return viseme(a, table) == viseme(b, table)
