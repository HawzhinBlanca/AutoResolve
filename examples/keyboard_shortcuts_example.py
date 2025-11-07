import tempfile
from pathlib import Path

from src.ui.keyboard_shortcuts import KeyCombination, ModifierKey, ShortcutContext, ShortcutManager

if __name__ == "__main__":
    # Create temporary directory for this example
    temp_dir = Path(tempfile.gettempdir()) / "autoresolve_shortcuts_example"
    temp_dir.mkdir(exist_ok=True)

    # Initialize manager
    manager = ShortcutManager(str(temp_dir))

    # Create custom profile
    profile_id = manager.create_profile("My Custom Profile", "Personal shortcut configuration")

    # Customize a shortcut
    new_combo = KeyCombination("p", [ModifierKey.CTRL, ModifierKey.SHIFT])
    conflicts = manager.customize_shortcut("playback.play", new_combo, profile_id)

    if conflicts:
        print(f"⚠️ Conflicts detected: {len(conflicts)}")

    # Register action handlers
    manager.register_action("toggle_playback", lambda: print("Play/Pause"))
    manager.register_action("save_project", lambda: print("Saving project..."))

    # Test keypress handling
    handled = manager.handle_keypress("space", set(), ShortcutContext.GLOBAL)
    print(f"✅ Keypress handled: {handled}")

    # Export profile
    export_path = temp_dir / "shortcuts.txt"
    manager.export_profile(profile_id, str(export_path))
    print("✅ Keyboard shortcuts system ready")
