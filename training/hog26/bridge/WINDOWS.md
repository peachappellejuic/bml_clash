# Running the Hog 2.6 bot on Windows with Google Play Games

Tested on Linux with a recorded match and a simulated window and mouse (Dec 24, 2026).
NOT yet run on Windows, with Google Play Games, or on a live game.
Friendly battles only, never ladder. No tapping until the team agrees (Supercell terms of service).

## 1. Install (PowerShell, once)
Install Python 3.12 from python.org and Google Play Games from play.google.com/googleplaygames. Then:

    git clone -b windows-live-play https://github.com/MuyiLin1/bml_clash
    cd bml_clash\training\hog26
    py -3.12 -m venv winenv
    winenv\Scripts\python -m pip install -r relay_requirements.txt safetensors pygame-ce openvino torch==2.15.0 torchvision
    winenv\Scripts\python -m pip install "..\..\clashvision[ml,ocr,capture]" pyautogui
    cd bridge

Download clashvision's models (about 80 MB):

    ..\winenv\Scripts\python -m clashcv download-weights --out ..\weights

The trained bot is not in git. Copy it from a teammate to `training\hog26\bot\075M\` (on the workstation it is
training/hog26/runs/v3/runs/S-batch8k-s0/at/075M). Do not commit `bot\`, `weights\` or `winenv\`.

## 2. The game
Install Clash Royale in Google Play Games and sign in to a SECOND account. Deck, with NO evolutions:
Hog Rider, Musketeer, Cannon, Ice Golem, Ice Spirit, Skeletons, Fireball, The Log.
Run it in a window (not full screen), as tall as fits. After step 3, do not move, cover or resize it.
Find the window's exact title:

    ..\winenv\Scripts\python window_tools.py

The commands below assume it is `Clash Royale`. Change it if yours is different.

## 3. Set up the screen (once per window size)
Start a training match, and right away, before anything covers a tower:

    ..\winenv\Scripts\python setup_screen.py "window:Clash Royale"

It takes a picture, so the match can carry on. Click the two corners of each thing it asks for (Backspace = undo).
Then open overlay.png: the grid must cover the arena and the green boxes must sit on their targets.
"Elixir reads" must match the elixir number in screen.png.

## 4. Watch only (no taps): play a training match yourself while this runs

    ..\winenv\Scripts\python live_play.py "window:Clash Royale" --config my_screen.yaml --bot ..\bot\075M --weights ..\weights\best_int8_openvino_model --cards ..\weights\cards.pt --ocr --log moves.jsonl

The elixir and hand it prints must match the game.

## 5. Only after the team agrees: play
Send a friendly battle from your phone, accept it on the PC, then run step 4 with `--tap mouse` added at the end.
The bot uses the real mouse, so keep your hands off it. To stop: push the mouse into the top-left corner of the
screen, or press Ctrl+C in PowerShell.

## If something is off
- screen.png is black: the game window cannot be captured this way. Stop and report it.
- Moves are printed but no card is played: the game is ignoring simulated clicks. Stop and report it.
- Cards land on the wrong tile: the window moved or was resized. Redo step 3.
