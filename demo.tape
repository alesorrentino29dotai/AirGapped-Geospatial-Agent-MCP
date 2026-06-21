# ===========================================================================
# Charmbracelet VHS tape — Air-Gapped Geospatial Agent demo
#
#   Render:  vhs demo.tape
#   Outputs: assets/demo.gif  (inline README embed)
#            assets/demo.mp4  (video)
#
# The tape drives scripts/demo.py, which runs the REAL anomaly-detection stack
# (real 8-D feature vectors, real cosine retrieval, real detectors) over the
# bundled sample reports with the LLM stubbed by an offline rule-based extractor
# — so no GPU/vLLM is required to record the demo. `docker compose up -d` is
# shown as part of the simulated bring-up inside the script.
# ===========================================================================

Output assets/demo.gif
Output assets/demo.mp4

# --- Dark, high-contrast theme tuned for an ops console look ---
Set Theme "Catppuccin Mocha"
Set FontFamily "JetBrains Mono"
Set FontSize 17
Set Width 1280
Set Height 860
Set Padding 24
Set Margin 16
Set MarginFill "#1e1e2e"
Set BorderRadius 10
Set TypingSpeed 45ms
Set PlaybackSpeed 1.0

# Activate the project venv and clear — hidden so the visible command is clean.
Hide
Type "source .venv/bin/activate && clear"
Enter
Show

Sleep 600ms

# Operator runs the pipeline.
Type "python scripts/demo.py"
Sleep 700ms
Enter

# Let the run play out (the script self-paces with realistic delays ~10s).
Sleep 13s

# Hold the final frame so the anomaly verdicts are readable.
Sleep 2500ms
