"""Play against a trained bot yourself, in the simulator (RoyaleSim), in a small window.

usage: python play_vs_bot.py [--bot FOLDER] [--deck A,B,...] [--speed 1.0] [--seed N] [--greedy]

You are BLUE (bottom). The bot is RED (top) and plays Hog 2.6, the deck it was trained on.
Your deck defaults to the same Hog 2.6; --deck takes 8 engine card names (see --list-cards).

Controls:
  click a card (or press 1-4), then click a tile: play it there (green tiles are legal)
  right click / Esc: cancel the selected card     Space: pause     R: restart     Q: quit

The game runs in the bot's own 0.5 s steps, exactly as in training: your move and the bot's
move both land at the next step. Positions are drawn smoothly between steps.
--speed below 1 slows the whole game down (0.7 is a good start).
"""
import argparse
import json
import random
import time
from pathlib import Path

import pygame
from royalegym import make_env
from royalegym.obs import SpatialObsBuilder
from royalelearn import Learner

from common import DECK

HERE = Path(__file__).resolve().parent
DEFAULT_BOT = HERE / "runs" / "v3" / "runs" / "S-batch8k-s0" / "at" / "075M"   # the run's last bot (75M steps)

TILE = 18000                 # engine units per tile
TX, TY = 18, 32              # arena tiles
S = 22                       # pixels per tile
TOP = 44                     # space above the arena (enemy info)
W = TX * S
AH = TY * S                  # arena height in pixels
HUD = 150
H = TOP + AH + HUD

C_BG = (24, 26, 30)
C_GRASS1, C_GRASS2 = (86, 140, 72), (80, 132, 67)
C_WATER = (60, 120, 190)
C_BRIDGE = (150, 112, 70)
C_BLUE, C_RED = (60, 130, 255), (235, 70, 70)
C_LEGAL = (120, 255, 120)
C_TEXT = (235, 235, 235)
C_ELIXIR = (200, 80, 220)

SHORT = {"HogRider": "Hog", "Musketeer": "Musk", "Cannon": "Can", "IceGolemite": "IGol",
         "IceSpirits": "ISp", "Skeletons": "Sk", "Fireball": "FB", "Log": "Log"}


def short(name):
    return SHORT.get(name, name[:4])


def to_px(x, y):
    """Engine frame -> screen pixels. Blue's king is at low y, drawn at the bottom."""
    return x / TILE * S, TOP + (TY - y / TILE) * S


class Game:
    def __init__(self, args):
        self.args = args
        self.bot = Learner.load_policy(args.bot, greedy=args.greedy)
        human = args.deck.split(",") if args.deck else list(DECK)
        record = Path(args.bot) / "policy.json"                 # a bot trained with the card count takes more numbers
        count = record.is_file() and json.loads(record.read_text())["env_spec"]["vector_size"] > 1783
        self.env = make_env(deck=(human, list(DECK)),          # (Blue's deck, Red's deck)
                            obs_builder=SpatialObsBuilder(enemy_card_cycle=count))
        self.cards = self.env.engine.cards()
        arena = self.env.engine.arena()
        self.water = arena.water_half_rows                      # half-rows, inclusive
        self.bridges = arena.bridges_half_cols                  # half-cols, inclusive
        self.reset(args.seed)

    def reset(self, seed):
        self.obs, _ = self.env.reset(seed=seed)
        self.state = self.prev = self.env.battle_state
        self.selected = None          # hand slot
        self.queued = None            # (slot, tx, ty) waiting for the next step
        self.last_step = time.perf_counter()
        self.paused = False
        self.log = []                 # recent plays, newest last
        self.rng = random.Random(seed)

    @property
    def step_s(self):
        return self.env.decision_ms / 1000 / self.args.speed

    def mask(self, slot):
        m = self.obs["blue"]["action_mask"]
        return m[1 + slot * TX * TY: 1 + (slot + 1) * TX * TY].reshape(TY, TX)

    def step(self):
        blue = 0
        if self.queued:
            slot, tx, ty = self.queued
            if self.mask(slot)[ty, tx]:
                blue = 1 + slot * TX * TY + ty * TX + tx
            self.queued = None
        red = int(self.bot(self.obs["red"]))
        before = self.state
        self.obs, _, term, trunc, _ = self.env.step({"blue": blue, "red": red})
        self.prev, self.state = before, self.env.battle_state
        for team, act in ((0, blue), (1, red)):
            if act:
                slot = (act - 1) // (TX * TY)
                card = before.players[team].hand[slot]
                who = "you" if team == 0 else "bot"
                self.log = (self.log + [(team, f"{self.clock(before)}  {who}: {self.cards[card].name}")])[-4:]

    def auto_human(self):
        """--shot test mode: play a random legal card now and then."""
        if self.rng.random() < 0.25:
            legal = [(s, tx, ty) for s in range(4) for ty in range(TY) for tx in range(TX) if self.mask(s)[ty, tx]]
            if legal:
                self.queued = self.rng.choice(legal)

    @staticmethod
    def clock(st):
        if st.overtime or st.tick >= st.regular_ticks:
            left, tag = st.regular_ticks + st.overtime_ticks - st.tick, "OT "
        else:
            left, tag = st.regular_ticks - st.tick, ""
        sec = max(0, left) * st.tick_ms // 1000
        return f"{tag}{sec // 60}:{sec % 60:02d}"

    # ---------------------------------------------------------------- input
    def slot_at(self, mx, my):
        y0 = TOP + AH + 52
        if not (y0 <= my <= y0 + 86):
            return None
        i = int((mx - 8) // ((W - 16) / 4))
        return i if 0 <= i < 4 else None

    def click(self, pos, button):
        mx, my = pos
        if button == 3:
            self.selected = None
            return
        slot = self.slot_at(mx, my)
        if slot is not None:
            self.selected = None if self.selected == slot else slot
            return
        if self.selected is not None and TOP <= my < TOP + AH:
            tx, ty = int(mx // S), int(TY - 1 - (my - TOP) // S)
            if self.mask(self.selected)[ty, tx]:
                self.queued = (self.selected, tx, ty)
                self.selected = None

    # ---------------------------------------------------------------- drawing
    def draw(self, scr, font, small, big):
        scr.fill(C_BG)
        for ty in range(TY):
            for tx in range(TX):
                c = C_GRASS1 if (tx + ty) % 2 else C_GRASS2
                scr.fill(c, (tx * S, TOP + (TY - 1 - ty) * S, S, S))
        lo, hi = self.water
        wy0, wy1 = to_px(0, (hi + 1) * TILE / 2)[1], to_px(0, lo * TILE / 2)[1]
        scr.fill(C_WATER, (0, wy0, W, wy1 - wy0))
        for a, b in self.bridges:
            scr.fill(C_BRIDGE, (a * S / 2, wy0, (b - a + 1) * S / 2, wy1 - wy0))

        if self.selected is not None:
            m = self.mask(self.selected)
            ov = pygame.Surface((S, S), pygame.SRCALPHA)
            ov.fill((*C_LEGAL, 70))
            for ty in range(TY):
                for tx in range(TX):
                    if m[ty, tx]:
                        scr.blit(ov, (tx * S, TOP + (TY - 1 - ty) * S))
        if self.queued:
            slot, tx, ty = self.queued
            r = pygame.Rect(tx * S, TOP + (TY - 1 - ty) * S, S, S)
            pygame.draw.rect(scr, (255, 255, 255), r, 2)

        a = 1.0 if self.paused else min(1.0, (time.perf_counter() - self.last_step) / self.step_s)
        prev = {e.uid: e for e in self.prev.entities}
        st = self.state
        for sp in st.spells:
            x, y = to_px(sp.x, sp.y)
            surf = pygame.Surface((3 * S, 3 * S), pygame.SRCALPHA)
            col = C_BLUE if sp.team == 0 else C_RED
            pygame.draw.circle(surf, (*col, 90), (1.5 * S, 1.5 * S), 1.5 * S)
            scr.blit(surf, (x - 1.5 * S, y - 1.5 * S))
            lbl = small.render(short(self.cards[sp.card_id].name), True, C_TEXT)
            scr.blit(lbl, lbl.get_rect(center=(x, y)))
        for e in sorted(st.entities, key=lambda e: (e.flying, -e.y)):
            p = prev.get(e.uid, e)
            ex, ey = p.x + (e.x - p.x) * a, p.y + (e.y - p.y) * a
            x, y = to_px(ex, ey)
            col = C_BLUE if e.team == 0 else C_RED
            rad = max(5, e.radius / TILE * S)
            if e.kind >= 2:                                   # king / princess tower
                half = (1.6 if e.kind == 2 else 1.3) * S
                pygame.draw.rect(scr, col, (x - half, y - half, 2 * half, 2 * half), border_radius=4)
                pygame.draw.rect(scr, (20, 20, 20), (x - half, y - half, 2 * half, 2 * half), 2, border_radius=4)
                lbl = small.render(str(e.hp), True, C_TEXT)
                scr.blit(lbl, lbl.get_rect(center=(x, y)))
                continue
            if e.kind == 1:                                   # building
                pygame.draw.rect(scr, col, (x - rad, y - rad, 2 * rad, 2 * rad), border_radius=3)
            elif e.deploy_ticks > 0:
                pygame.draw.circle(scr, col, (x, y), rad, 2)
            else:
                pygame.draw.circle(scr, col, (x, y), rad)
                if e.flying:
                    pygame.draw.circle(scr, (255, 255, 255), (x, y), rad, 1)
            if e.card_id >= 0:
                lbl = small.render(short(self.cards[e.card_id].name), True, C_TEXT)
                scr.blit(lbl, lbl.get_rect(center=(x, y)))
            if e.max_hp > 0 and e.hp < e.max_hp:
                bw = max(14, 2 * rad)
                scr.fill((30, 30, 30), (x - bw / 2, y - rad - 6, bw, 4))
                scr.fill(col, (x - bw / 2, y - rad - 6, bw * e.hp / e.max_hp, 4))

        me, bot = st.players
        txt = font.render(f"BOT  crowns {bot.crowns}", True, C_RED)
        scr.blit(txt, (8, 12))
        clk = big.render(self.clock(st) + ("  x2" if st.elixir_rate == 2 else "  x3" if st.elixir_rate == 3 else ""),
                         True, C_TEXT)
        scr.blit(clk, clk.get_rect(topright=(W - 8, 6)))

        y0 = TOP + AH
        txt = font.render(f"YOU  crowns {me.crowns}", True, C_BLUE)
        scr.blit(txt, (8, y0 + 6))
        nxt = small.render(f"next: {short(self.cards[me.next_card].name) if me.next_card >= 0 else '-'}", True, C_TEXT)
        scr.blit(nxt, nxt.get_rect(topright=(W - 8, y0 + 9)))
        elixir = me.elixir_milli / 1000
        bx, bw = 8, W - 16
        scr.fill((50, 30, 55), (bx, y0 + 30, bw, 14))
        scr.fill(C_ELIXIR, (bx, y0 + 30, bw * min(elixir, 10) / 10, 14))
        for i in range(1, 10):
            scr.fill(C_BG, (bx + bw * i / 10, y0 + 30, 1, 14))
        lbl = small.render(f"{elixir:.1f}", True, C_TEXT)
        scr.blit(lbl, lbl.get_rect(center=(bx + bw / 2, y0 + 37)))
        cw = (W - 16) / 4
        for i, cid in enumerate(me.hand):
            r = pygame.Rect(8 + i * cw + 3, y0 + 52, cw - 6, 86)
            ok = cid >= 0 and self.mask(i).any()
            pygame.draw.rect(scr, (70, 70, 90) if ok else (45, 45, 50), r, border_radius=8)
            if self.selected == i:
                pygame.draw.rect(scr, C_LEGAL, r, 3, border_radius=8)
            elif self.queued and self.queued[0] == i:
                pygame.draw.rect(scr, (255, 255, 255), r, 3, border_radius=8)
            if cid >= 0:
                c = self.cards[cid]
                n = font.render(short(c.name), True, C_TEXT if ok else (130, 130, 130))
                scr.blit(n, n.get_rect(center=(r.centerx, r.centery - 10)))
                cost = font.render(str(c.elixir), True, C_ELIXIR)
                scr.blit(cost, cost.get_rect(center=(r.centerx, r.centery + 18)))
            k = small.render(str(i + 1), True, (160, 160, 160))
            scr.blit(k, (r.x + 5, r.y + 3))

        for j, (team, line) in enumerate(self.log):
            t = font.render(line, True, (150, 190, 255) if team == 0 else (255, 150, 150))
            r = t.get_rect(topleft=(6, TOP + 4 + j * 20))
            scr.fill((0, 0, 0), r.inflate(6, 2))
            scr.blit(t, r)
        if self.paused:
            self.banner(scr, big, "PAUSED (space)")
        if st.game_over:
            msg = {0: "YOU WIN", 1: "BOT WINS"}.get(st.winner, "DRAW")
            self.banner(scr, big, f"{msg}  {me.crowns}-{bot.crowns}   R: again  Q: quit")

    @staticmethod
    def banner(scr, big, text):
        t = big.render(text, True, (255, 255, 255))
        r = t.get_rect(center=(W / 2, TOP + AH / 2))
        scr.fill((0, 0, 0), r.inflate(20, 14))
        scr.blit(t, r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", default=str(DEFAULT_BOT), help="trained bot folder (a run folder = its newest checkpoint)")
    ap.add_argument("--deck", help="your 8 cards, comma separated engine names (default: Hog 2.6)")
    ap.add_argument("--speed", type=float, default=1.0, help="game speed; below 1 is slower")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--greedy", action="store_true", help="bot always picks its top move (default: samples, as in its tests)")
    ap.add_argument("--list-cards", action="store_true", help="print every engine card name and quit")
    ap.add_argument("--shot", help=argparse.SUPPRESS)       # test: random human, save a PNG after --seconds
    ap.add_argument("--seconds", type=float, default=20, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.list_cards:
        env = make_env(deck=list(DECK))
        print(", ".join(sorted(c.name for c in env.engine.cards())))
        return
    if args.deck and len(args.deck.split(",")) != 8:
        ap.error("--deck needs exactly 8 card names")

    print("loading bot and simulator ...", flush=True)
    game = Game(args)
    pygame.init()
    scr = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Clash bot: you (blue) vs bot (red)")
    font = pygame.font.SysFont("dejavusans", 15, bold=True)
    small = pygame.font.SysFont("dejavusans", 10)
    big = pygame.font.SysFont("dejavusans", 20, bold=True)
    clock = pygame.time.Clock()
    t_end = time.perf_counter() + args.seconds if args.shot else None
    seed = args.seed
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEBUTTONDOWN and not game.paused:
                game.click(ev.pos, ev.button)
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q,):
                    running = False
                elif ev.key == pygame.K_ESCAPE:
                    game.selected = None
                elif ev.key == pygame.K_SPACE:
                    game.paused = not game.paused
                    game.last_step = time.perf_counter()
                elif ev.key == pygame.K_r:
                    seed += 1
                    game.reset(seed)
                elif pygame.K_1 <= ev.key <= pygame.K_4 and not game.paused:
                    s = ev.key - pygame.K_1
                    game.selected = None if game.selected == s else s
        now = time.perf_counter()
        if not game.paused and not game.state.game_over and now - game.last_step >= game.step_s:
            if args.shot:
                game.auto_human()
            game.step()
            game.last_step = now
        game.draw(scr, font, small, big)
        pygame.display.flip()
        if t_end and now >= t_end:
            pygame.image.save(scr, args.shot)
            print(f"saved {args.shot} at {game.clock(game.state)}")
            running = False
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
