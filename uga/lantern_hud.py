"""Public visual layout of the Lantern Post desktop game (960 × 540).
Only display geometry / normal HUD colors are shared, not world or quest state.
"""
SIZE = 960, 540
MAP_X, MAP_Y, CELL = 20, 45, 10
COLS, ROWS = 15, 11
DIR = ((0, -1), (1, 0), (0, 1), (-1, 0))
FLOOR = (161, 164, 148)
WALL = (48, 65, 72)
AVATAR = (48, 219, 234)
GOLD = (249, 195, 85)
INK = (18, 32, 42)
MINT = (96, 207, 175)
ROSE = (215, 106, 124)
SEALS = {'tide': (70, 171, 220), 'ember': (225, 124, 80), 'iris': (166, 130, 211)}
NAMES = {'tide': '潮蓝', 'ember': '余烬', 'iris': '紫鸢'}
PROMPT = (363, 320, 596, 355)
DIALOG = (56, 367, 904, 496)
OPTIONS = ((126, 329, 834, 383), (126, 392, 834, 446))
CLUE_AT = (796, 421)

def center(tile):
    x, y = tile
    return MAP_X + x * CELL + CELL // 2, MAP_Y + y * CELL + CELL // 2
