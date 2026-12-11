"""Screen-only policy for the Lantern Post. No game engine, seed, witness, IPC or OS input."""
from collections import deque
from dataclasses import dataclass
from . import lantern_hud as h


def near(a, b, tolerance=14):
    return max(abs(x-y) for x, y in zip(a[:3], b)) <= tolerance


def stamp(im, color, points):
    return all(near(im.getpixel(p), color) for p in points)


def seal(im, p):
    x, y = p
    for name, color in h.SEALS.items():
        if stamp(im, color, ((x,y),(x-3,y),(x+3,y),(x,y-3))):
            return name
    return None


def direction(im):
    free, players, goals = set(), [], []
    for y in range(h.ROWS):
        for x in range(h.COLS):
            tile = (x,y); cx,cy = h.center(tile); c = im.getpixel((cx,cy))
            if near(c, h.FLOOR): free.add(tile)
            elif near(c, h.AVATAR): players.append(tile); free.add(tile)
            elif near(c, h.GOLD): goals.append(tile); free.add(tile)
            elif not near(c,h.WALL): return None
    if len(players) != 1 or len(goals) != 1: return None
    start, goal = players[0], goals[0]
    cx,cy = h.center(start)
    dirs = [i for i,(dx,dy) in enumerate(h.DIR) if near(im.getpixel((cx+4*dx, cy+4*dy)), h.AVATAR)]
    if len(dirs) != 1: return None
    # The plan is rebuilt from the newly captured map, not from attempted inputs.
    q = deque([start]); prev = {start: None}
    while q and goal not in prev:
        x,y = q.popleft()
        for dx,dy in h.DIR:
            n = (x+dx, y+dy)
            if n in free and n not in prev:
                prev[n] = (x,y); q.append(n)
    if goal not in prev: return None
    path = [goal]
    while path[-1] != start: path.append(prev[path[-1]])
    nx,ny = path[-2]; desired = h.DIR.index((nx-start[0],ny-start[1]))
    turn = (desired-dirs[0]) % 4
    return ('W' if turn == 0 else 'A' if turn == 3 else 'D'), len(path)-1


@dataclass
class Policy:
    memory: str | None = None

    def decide(self, im):
        if im.size != h.SIZE: return {'state':'unknown','reason':'unexpected_size'}
        def is_bar(color,x,y,width):
            return stamp(im,color,[(x+i,y) for i in (0,3,width//2,width-3,width)])
        if is_bar(h.MINT,216,154,528) and is_bar(h.MINT,216,364,528):
            return {'state':'ending','reason':'ending_card_visible'}
        if is_bar(h.ROSE,216,154,528) and is_bar(h.ROSE,216,364,528):
            return {'state':'failed','reason':'wrong_answer_card'}
        if is_bar(h.GOLD,126,310,708):
            rows = [seal(im,(172,(r[1]+r[3])//2)) for r in h.OPTIONS]
            if not self.memory or None in rows or len(set(rows))!=len(rows) or rows.count(self.memory)!=1:
                return {'state':'unknown','reason':'unverified_memory_or_choice'}
            i = rows.index(self.memory)
            return {'state':'choice','click':i,'reason':'match_earlier_seal','memory':self.memory,'rows':rows}
        if is_bar(h.GOLD,56,367,848) and is_bar(h.MINT,848,471,24):
            clue = seal(im,h.CLUE_AT)
            if clue:
                if self.memory and self.memory != clue: return {'state':'unknown','reason':'conflicting_clues'}
                self.memory = clue
            return {'state':'dialogue','key':'Space','reason':'visible_continue','memory':self.memory}
        if is_bar(h.MINT,363,320,233):
            return {'state':'interact','key':'F','reason':'visible_interaction'}
        nav = direction(im)
        if not nav: return {'state':'unknown','reason':'map_or_heading_unreadable'}
        key, left = nav
        return {'state':'navigate','key':key,'reason':'shortest_walkable_path','cells_left':left}
