"""Teach the bot where things are on your screen. Do it once, and again if you resize the game window.

    python setup_screen.py "window:Clash Royale"        (or screen:x,y,w,h, adb:SERIAL, or a screenshot file)

Be in a battle, with all six towers standing. It finds the arena from the towers, then asks you to click the
top-left and bottom-right corner of a few things. Backspace = undo, Esc = quit.
Writes my_screen.yaml (pass it to live_play.py with --config) and overlay.png (look at it!).
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASK = [("elixir_bar", "the ELIXIR BAR: the whole 0-10 bar, without the drop on its left"),
       ("card0", "hand CARD 1 (left)"), ("card3", "hand CARD 4 (right)"),
       ("next_card", "the small NEXT card"), ("timer", "the CLOCK numbers (like 2:41)")]


def find_grid(frame, weights):
    """18x32 grid in pixels, from the towers: x from their centres, y from the bottom of their bases."""
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(str(weights))
    r = model.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]
    xs, ys, mid = [], [], None
    boxes = [(model.names[int(c)], b) for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]
    kings = [b for n, b in boxes if n.startswith("king-tower") and "bar" not in n]
    side = [b for n, b in boxes if n.rstrip("01") in ("queen-tower", "cannoneer-tower", "dagger-duchess-tower")]
    if len(kings) != 2 or len(side) != 4:
        sys.exit(f"found {len(kings)} king towers and {len(side)} side towers, need 2 and 4: "
                 "take it early in a battle, with nothing covering the towers")
    mid = (kings[0][0] + kings[0][2] + kings[1][0] + kings[1][2]) / 4
    cy = sum(b[3] for b in kings) / 2
    for b in kings:
        ys.append((31 if b[3] > cy else 5, b[3]))
    for b in side:
        xs.append((14.5 if (b[0] + b[2]) / 2 > mid else 3.5, (b[0] + b[2]) / 2))
        ys.append((27 if b[3] > cy else 8, b[3]))
    (tw, x0), (th, y0) = (np.polyfit(*zip(*v), 1) for v in (xs, ys))
    err = max(max(abs(x0 + tw * t - p) / tw for t, p in xs), max(abs(y0 + th * t - p) / th for t, p in ys))
    print(f"arena found: tile {tw:.1f} x {th:.1f} px, worst tower error {err:.2f} tiles")
    if err > 0.5:
        sys.exit("the towers do not line up: take a new picture with nothing covering them")
    return x0, y0, x0 + 18 * tw, y0 + 32 * th


def ask_boxes(frame, ask):
    """Two clicks per box -> {name: (x0, y0, x1, y1)} in frame pixels."""
    import cv2
    import pygame
    pygame.init()
    h, w = frame.shape[:2]
    dw, dh = pygame.display.get_desktop_sizes()[0]
    k = min(1.0, (dh - 190) / h, (dw - 40) / w)
    size = (int(w * k), int(h * k))
    scr = pygame.display.set_mode((max(size[0], 640), size[1] + 40))
    pygame.display.set_caption("Set up the bot's screen")
    img = pygame.image.frombuffer(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2RGB).tobytes(), size, "RGB")
    font, pts = pygame.font.Font(None, 24), []
    while len(pts) < 2 * len(ask):
        scr.fill((20, 20, 20))
        scr.blit(img, (0, 40))
        name = ask[len(pts) // 2][1]
        corner = "BOTTOM-RIGHT" if len(pts) % 2 else "TOP-LEFT"
        scr.blit(font.render(f"Click the {corner} corner of {name}", True, (255, 255, 0)), (6, 10))
        for i, (x, y) in enumerate(pts):
            pygame.draw.circle(scr, (0, 255, 0), (int(x * k), int(y * k) + 40), 3)
            if i % 2:
                (a, b) = pts[i - 1]
                pygame.draw.rect(scr, (0, 255, 0), (a * k, b * k + 40, (x - a) * k, (y - b) * k), 1)
        pygame.display.flip()
        e = pygame.event.wait()
        if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
            sys.exit("stopped, nothing saved")
        if e.type == pygame.KEYDOWN and e.key == pygame.K_BACKSPACE and pts:
            pts.pop()
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and e.pos[1] >= 40:
            p = (e.pos[0] / k, (e.pos[1] - 40) / k)
            if len(pts) % 2 and (p[0] <= pts[-1][0] or p[1] <= pts[-1][1]):
                pts.pop()                                       # not below-right of the first corner: ask again
            else:
                pts.append(p)
    pygame.quit()
    return {n: (*pts[2 * i], *pts[2 * i + 1]) for i, (n, _) in enumerate(ask)}


def build_config(frame, grid, boxes):
    from clashcv.config import ScreenConfig
    h, w = frame.shape[:2]
    frac = lambda b: tuple(round(float(v) / s, 4) for v, s in zip(b, (w, h, w, h)))
    a, b = boxes["card0"], boxes["card3"]
    cfg = ScreenConfig()
    cfg.cards = [frac([p + (q - p) * i / 3 for p, q in zip(a, b)]) for i in range(4)]
    cfg.grid_box = cfg.arena = tuple(min(1.0, max(0.0, v)) for v in frac(grid))
    cfg.elixir_bar, cfg.next_card, cfg.timer = (frac(boxes[n]) for n in ("elixir_bar", "next_card", "timer"))
    cfg.hand = (0.0, max(0.0, cfg.cards[0][1] - 0.02), 1.0, 1.0)
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("--weights", default=str(HERE.parent / "weights/best.pt"))
    ap.add_argument("--out", default="my_screen.yaml")
    a = ap.parse_args()
    import cv2
    from clashcv.capture import open_source
    from clashcv.perception.gauges import read_elixir
    from clashcv.regions import Grid, to_pixels
    from window_tools import resolve

    if Path(a.source).is_file():
        frame = cv2.imread(a.source)
    else:
        frame = next(iter(open_source(resolve(a.source))))
    cv2.imwrite("screen.png", frame)
    h, w = frame.shape[:2]
    grid = find_grid(frame, a.weights)
    cfg = build_config(frame, grid, ask_boxes(frame, ASK))
    cfg.save(a.out)
    vis, g = frame.copy(), Grid(cfg, w, h)
    for c in range(19):
        cv2.line(vis, g.tile_to_pixel(c, 0), g.tile_to_pixel(c, 32), (255, 255, 255), 1)
    for r in range(33):
        cv2.line(vis, g.tile_to_pixel(0, r), g.tile_to_pixel(18, r), (255, 255, 255), 1)
    for name, box in [("elixir", cfg.elixir_bar), ("next", cfg.next_card), ("clock", cfg.timer),
                      *((f"card{i + 1}", c) for i, c in enumerate(cfg.cards))]:
        x0, y0, x1, y1 = to_pixels(box, w, h)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(vis, name, (x0, y0 - 4), 0, 0.5, (0, 255, 0), 1)
    cv2.imwrite("overlay.png", vis)
    print(f"elixir reads {read_elixir(frame, cfg)}: compare with screen.png\nsaved {a.out} and overlay.png")


if __name__ == "__main__":
    main()
